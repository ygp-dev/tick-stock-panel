import { useEffect, useRef, useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { api, type PipelineJob } from './api'
import { DAILY_DATA_QUERY_PREFIXES, QK } from './queryKeys'

export type AsyncJobStart = { job_id: string; reused?: boolean }

/**
 * 手动同步端点(/async 变体)的公共轮询壳。
 * 后端复用 pipeline job_store: launch 立即拿 job_id, 之后 1s 轮询进度,
 * 终态统一失效消费这些数据的查询, 并把完整 job (含 result) 交给 onDone。
 */
export function useAsyncSyncJob(options: {
  onDone?: (job: PipelineJob) => void
  invalidateOnDone?: boolean
} = {}) {
  const qc = useQueryClient()
  const [jobId, setJobId] = useState<string | null>(null)
  const [launching, setLaunching] = useState(false)
  const onDoneRef = useRef(options.onDone)
  onDoneRef.current = options.onDone
  const invalidateOnDone = options.invalidateOnDone !== false

  const query = useQuery({
    queryKey: QK.pipelineJob(jobId ?? ''),
    queryFn: () => api.pipelineJob(jobId!),
    enabled: !!jobId,
    refetchInterval: (q: any) => {
      const j = q.state.data
      return j && (j.status === 'succeeded' || j.status === 'failed') ? false : 1_000
    },
  })
  const job = query.data ?? null
  const done = !!job && (job.status === 'succeeded' || job.status === 'failed')
  const isRunning = !!jobId && !done

  const handledRef = useRef<string | null>(null)
  useEffect(() => {
    if (!jobId || !done || !job || handledRef.current === jobId) return
    handledRef.current = jobId
    if (invalidateOnDone) {
      qc.invalidateQueries({ queryKey: QK.dataStatus })
      qc.invalidateQueries({ queryKey: QK.pipelineJobs })
      qc.invalidateQueries({ queryKey: QK.indexQuotes })
      qc.invalidateQueries({ queryKey: QK.extData })
      qc.invalidateQueries({ queryKey: ['index-daily'] })
      qc.invalidateQueries({ predicate: q => DAILY_DATA_QUERY_PREFIXES.has(String(q.queryKey[0])) })
    }
    onDoneRef.current?.(job)
  }, [jobId, done, job, invalidateOnDone, qc])

  const launch = async (trigger: () => Promise<AsyncJobStart>) => {
    setLaunching(true)
    try {
      const { job_id } = await trigger()
      handledRef.current = null
      setJobId(job_id)
    } finally {
      setLaunching(false)
    }
  }

  const cancel = async () => {
    if (!jobId) return
    await api.pipelineJobCancel(jobId)
    qc.invalidateQueries({ queryKey: QK.pipelineJob(jobId) })
  }

  return { jobId, launch, launching, isRunning, job, done, cancel }
}
