import json
import os
import subprocess

RAW_VIDEO = "skyeye_demo_raw.mp4"
ARCH_IMAGE = "arch_diagram.png"
VOICE = "en-US-AndrewNeural"
OUT_DIR = "demo_build"
FINAL_VIDEO = "skyeye_demo_final.mp4"

os.makedirs(OUT_DIR, exist_ok=True)

# (name, kind, start_sec, end_sec, script_text)
SCENES = [
    (
        "01_intro", "image", 0, 0,
        "Hi, I’m Dinesh Thumma, and this is SkyEye, a drone security analyst I built for the FlytBase assignment. "
        "SkyEye is a two-stage video intelligence pipeline: ingest once, store everything, and query many times. "
        "Stage One is ingestion. We take drone footage and optional GPS and altitude telemetry, then sample frames on a fixed interval—"
        "one second by default—or whenever motion crosses a threshold. That way we don’t waste model calls on empty scenes. "
        "Each sampled frame goes through two perception paths: an aerial YOLOv8 detector for grounded people and vehicles, "
        "and Florence-2, our default captioner after retiring BLIP because it hallucinated objects. "
        "Their outputs, along with telemetry, text and image embeddings, and rule-based events and alerts, are batched into a single SQLite index: index.db. "
        "The whole ingest runs as a cancellable background job, and captions, events, and alerts stream to the UI over SSE while it runs. "
        "Stage Two is querying. A LangChain agent sits on top of that index with nine tools—"
        "search, timeline, object lookup, events, alerts, spatial radius queries, summaries, and on-demand frame inspection. "
        "It answers from the index first, trims its own context with middleware, and only escalates to a VLM when visual verification is actually needed. "
        "You can drive it from the React workspace or the skyeye CLI."
    ),
    (
        "02_kickoff", "video", 76, 116,
        "Let’s see it in action. In the React workspace, we choose Florence-2 as our captioner alongside Ollama embeddings and Cerebras for the agent LLM, "
        "then kick off indexing on a full one-minute aerial clip. "
        "As the background job runs, live captions and YOLOv8 object detections immediately stream into the interface over SSE."
    ),
    (
        "03_dashboard_alerts", "video", 149, 183,
        "Opening the dashboard shows all previously processed flights persisted in SQLite with their caption, event, alert, and query counts. "
        "Returning to the active run, the rule engine has already triggered proximity alerts—and clicking any alert jumps the player straight to that exact frame."
    ),
    (
        "04_indexed_library", "video", 261, 302,
        "Once ingestion finishes, we switch over to the analyst chat. "
        "First, we ask how many videos have been indexed. The agent queries the database and returns all eight indexed drone clips with their status and frame counts."
    ),
    (
        "05_objects_and_activity", "video", 327, 383,
        "Next, we ask how many objects were detected in flight two clip five. The agent aggregates cars, buses, trucks, and persons with exact timestamp windows. "
        "Following up on suspicious activity, it correlates high-severity loitering, person-vehicle proximity, sustained presence, and repeat sightings into a structured security breakdown."
    ),
    (
        "06_summary_and_edgecase", "video", 388, 403,
        "After generating a full narrative summary of the flight, we test a tricky edge case at the fifty-four-second mark where a proximity alert was flagged."
    ),
    (
        "07_false_positive", "video", 430, 446,
        "Asking the agent if a person was near vehicles at zero-fifty-four initially relies on the fast caption index—which returns a false positive claiming people are walking near the parked vehicles."
    ),
    (
        "08_vlm_prompt", "video", 463, 469,
        "To verify visually, we ask the exact same question—this time instructing the agent to confirm with an on-demand VLM."
    ),
    (
        "09_vlm_verified", "video", 522, 535,
        "With Qwen2.5-VL running locally via Ollama, the agent inspects the cached raw frame directly and corrects the record: no person is visible near the vehicles."
    ),
    (
        "10_recommendations", "video", 552, 573,
        "Finally, we ask for recommended next actions, and the agent synthesizes the verified timeline and alerts into concrete follow-up steps for the operator."
    ),
]


def get_duration(path: str) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "json", path
    ])
    return float(json.loads(out)["format"]["duration"])


segment_files = []

for name, kind, start, end, text in SCENES:
    mp3_path = os.path.join(OUT_DIR, f"{name}.mp3")
    seg_path = os.path.join(OUT_DIR, f"{name}.mp4")
    segment_files.append(f"{name}.mp4")

    print(f"[+] Generating TTS for {name}...")
    subprocess.run([
        "uvx", "edge-tts", "--voice", VOICE, "--text", text, "--write-media", mp3_path
    ], check=True)
    aud_dur = get_duration(mp3_path)
    target_dur = aud_dur + 0.5  # 500ms clean pause between sections

    if kind == "image":
        vf = (
            "scale=1920:1200:force_original_aspect_ratio=decrease,"
            "pad=1920:1200:(ow-iw)/2:(oh-ih)/2:color=#0f172a,fps=30,format=yuv420p"
        )
        subprocess.run([
            "ffmpeg", "-y", "-loop", "1", "-i", ARCH_IMAGE, "-i", mp3_path,
            "-vf", vf, "-t", f"{target_dur:.2f}",
            "-c:v", "libx264", "-tune", "stillimage", "-crf", "18", "-preset", "fast",
            "-c:a", "aac", "-b:a", "192k", seg_path
        ], check=True)
    else:
        raw_slice = os.path.join(OUT_DIR, f"{name}_raw.mp4")
        clip_len = end - start
        subprocess.run([
            "ffmpeg", "-y", "-ss", str(start), "-t", str(clip_len), "-i", RAW_VIDEO,
            "-vf", "fps=30,format=yuv420p",
            "-an", "-c:v", "libx264", "-crf", "18", "-preset", "fast", raw_slice
        ], check=True)

        vid_dur = get_duration(raw_slice)

        if target_dur >= vid_dur:
            # Audio is longer than clip: freeze last frame so nothing is rushed
            pad = target_dur - vid_dur
            vf = f"tpad=stop_mode=clone:stop_duration={pad:.2f},fps=30,format=yuv420p"
            final_dur = target_dur
        elif vid_dur / target_dur <= 1.35:
            # Clip is slightly longer: gently speed up video so all clicks stay in sync
            pts_factor = target_dur / vid_dur
            vf = f"setpts={pts_factor:.5f}*PTS,fps=30,format=yuv420p"
            final_dur = target_dur
        else:
            # Clip is noticeably longer: keep 1x speed so UI reads naturally, pad trailing audio silence
            vf = "fps=30,format=yuv420p"
            final_dur = vid_dur

        subprocess.run([
            "ffmpeg", "-y", "-i", raw_slice, "-i", mp3_path,
            "-vf", vf, "-af", f"apad=whole_dur={final_dur:.2f}",
            "-t", f"{final_dur:.2f}",
            "-c:v", "libx264", "-crf", "18", "-preset", "fast",
            "-c:a", "aac", "-b:a", "192k", seg_path
        ], check=True)

concat_txt = os.path.join(OUT_DIR, "concat.txt")
with open(concat_txt, "w") as f:
    for seg in segment_files:
        f.write(f"file '{seg}'\n")

print("[+] Stitching final demo...")
subprocess.run([
    "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_txt,
    "-c", "copy", FINAL_VIDEO
], check=True)

print(f"[✓] Done! Saved to {FINAL_VIDEO} ({get_duration(FINAL_VIDEO):.1f}s)")