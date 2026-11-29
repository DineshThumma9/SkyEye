import { useAppStore } from '@/store/useAppStore'
import { PipelineStatusBanner } from './PipelineStatusBanner'
import { QueryBar } from './QueryBar'
import { ResponsePanel } from './ResponsePanel'
import { VideoDropzone } from './VideoDropzone'
import { VideoPlayer } from './VideoPlayer'

export function WorkspaceView() {
  const videoUrl = useAppStore((s) => s.videoUrl)

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3 p-4">
      {videoUrl ? <VideoPlayer /> : <VideoDropzone />}
      <PipelineStatusBanner />
      <ResponsePanel />
      <QueryBar />
    </div>
  )
}
