// Browser / Node 20+. Pass a WAV Blob and a portrait path under ComfyUI/input.
export function livingCast(base = "http://127.0.0.1:8188") {
  async function request(path, options) {
    const response = await fetch(new URL(path, base), options)
    if (!response.ok) {
      const details = await response.json().catch(() => null)
      throw new Error(details?.error || `LivingCast HTTP ${response.status}`)
    }
    return response.json()
  }

  const jobPath = id => "/livingcast/jobs/" + encodeURIComponent(id)
  return {
    info: () => request("/livingcast/info"),
    submit({ portrait, audio, emotion = "none", fps = 25,
             embed_audio = false, keep_uploaded_audio = false }) {
      const body = new FormData()
      body.append("portrait", portrait)
      body.append("audio", audio, "dialogue.wav")
      body.append("emotion", emotion)
      body.append("fps", String(fps))
      body.append("embed_audio", String(embed_audio))
      body.append("keep_uploaded_audio", String(keep_uploaded_audio))
      return request("/livingcast/render", { method: "POST", body })
    },
    cancel: id => request(jobPath(id), { method: "DELETE" }),
    async status(id) {
      const job = await request(jobPath(id))
      if (job.video_url) job.video_url = new URL(job.video_url, base).href
      return job
    }
  }
}
