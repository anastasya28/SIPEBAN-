import { useCallback, useRef, useState } from 'react'
import api from '../api'

/**
 * Bungkus pemanggilan endpoint /api/results/* dengan state loading/error/empty
 * yang konsisten. 404 dari backend berarti "training belum pernah sukses".
 *
 * Mengembalikan { data, loading, errorStatus, errorMessage, load }.
 * `load` bersifat stabil (aman dipakai di dependency array useEffect).
 */
export function useApiResource(fetcher) {
  const fetcherRef = useRef(fetcher)
  fetcherRef.current = fetcher

  const requestId = useRef(0)
  const [state, setState] = useState({
    data: null,
    loading: false,
    errorStatus: null, // 404 | 'other' | null
    errorMessage: '',
  })

  const load = useCallback(async (...args) => {
    const id = ++requestId.current
    setState((s) => ({ ...s, loading: true, errorStatus: null, errorMessage: '' }))
    try {
      const data = await fetcherRef.current(...args)
      if (id !== requestId.current) return // ada request yang lebih baru
      setState({ data, loading: false, errorStatus: null, errorMessage: '' })
    } catch (e) {
      if (id !== requestId.current) return
      if (e instanceof api.ApiError && e.status === 404) {
        setState({ data: null, loading: false, errorStatus: 404, errorMessage: '' })
      } else {
        setState({
          data: null,
          loading: false,
          errorStatus: 'other',
          errorMessage: e.message || 'Gagal memuat data.',
        })
      }
    }
  }, [])

  return { ...state, load }
}
