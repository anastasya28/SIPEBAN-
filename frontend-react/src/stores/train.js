import { create } from 'zustand'
import api from '../api'

let pollTimer = null

/** Turunan dari getters Pinia (isRunning / isSuccess / isFailed). */
export function jobFlags(job) {
  return {
    isRunning: !!job && ['pending', 'running'].includes(job.status),
    isSuccess: !!job && job.status === 'success',
    isFailed: !!job && job.status === 'failed',
  }
}

export const useTrainStore = create((set, get) => ({
  upload: null, // { filename, input_mode, input_path, size_bytes }
  job: null, // { job_id, status, progress, stage, error, result_summary, logs }
  polling: false,
  hasResults: false, // apakah /api/results/dashboard pernah sukses
  checkedResults: false,
  error: '',

  setError: (error) => set({ error }),

  async checkExistingResults() {
    try {
      await api.getDashboard()
      set({ hasResults: true })
    } catch {
      set({ hasResults: false })
    } finally {
      set({ checkedResults: true })
    }
  },

  async loadLatestJob() {
    try {
      const job = await api.getLatestJob()
      set({ job })
      if (job.status === 'running' || job.status === 'pending') {
        get().startPolling(job.job_id)
      } else if (job.status === 'success') {
        set({ hasResults: true })
      }
    } catch {
      // belum pernah ada job — tidak apa-apa
    }
  },

  async doUpload(file) {
    set({ error: '' })
    const upload = await api.uploadFile(file)
    set({ upload })
    return upload
  },

  async startTraining(overrides = {}) {
    const { upload } = get()
    if (!upload) throw new Error('Belum ada file yang diupload.')
    set({ error: '' })
    const payload = {
      input_mode: upload.input_mode,
      input_path: upload.input_path,
      ...overrides,
    }
    const res = await api.startTraining(payload)
    set({ job: { ...res, progress: 0, stage: 'memulai' } })
    get().startPolling(res.job_id)
    return res
  },

  startPolling(jobId) {
    set({ polling: true })
    clearInterval(pollTimer)
    pollTimer = setInterval(async () => {
      try {
        const status = await api.getTrainStatus(jobId, true)
        set({ job: status })
        if (status.status === 'success') {
          set({ hasResults: true })
          get().stopPolling()
        } else if (status.status === 'failed') {
          set({ error: status.error || 'Training gagal.' })
          get().stopPolling()
        }
      } catch (e) {
        set({ error: e.message })
        get().stopPolling()
      }
    }, 2500)
  },

  stopPolling() {
    clearInterval(pollTimer)
    pollTimer = null
    set({ polling: false })
  },
}))
