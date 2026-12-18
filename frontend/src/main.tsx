import { QueryClient, QueryClientProvider, useMutation, useQueryClient } from '@tanstack/react-query'
import { Activity, ArrowRight, BarChart3, BookOpen, Camera, ChevronRight, CircleAlert, CloudUpload, FlaskConical, History, ImagePlus, LayoutDashboard, Leaf, Menu, MessageCircle, ScanLine, Settings2, ShieldCheck, Sprout, X } from 'lucide-react'
import { createContext, useContext, useEffect, useRef, useState, type FormEvent, type ReactNode } from 'react'
import { BrowserRouter, Link, NavLink, Route, Routes, useNavigate } from 'react-router-dom'
import { Area, AreaChart, Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, hostedBackend, params, scanImage, useApi, type Analytics, type Lang, type Model, type Scan, type Settings } from './api'
import { translate, type Key } from './i18n'
import { Assistant, Encyclopedia, HistoryPage, ResultPage, SettingsPage } from './pages'
import './style.css'

const client = new QueryClient({ defaultOptions: { queries: { staleTime: 15000, retry: 1 } } })
const Preferences = createContext<{ lang: Lang; preferences: Settings; save: (settings: Settings) => Promise<void> }>({
  lang: 'en', preferences: { language: 'en', theme: 'light', threshold: null }, save: async () => {},
})
export const useLanguage = () => {
  const { lang } = useContext(Preferences)
  return { lang, t: (key: Key) => translate(lang, key) }
}
export const usePreferences = () => useContext(Preferences)

const nav = [
  ['dashboard', '/', LayoutDashboard], ['scan', '/scan', ScanLine],
  ['history', '/history', History], ['analytics', '/analytics', BarChart3],
  ['encyclopedia', '/diseases', BookOpen], ['assistant', '/assistant', MessageCircle], ['settings', '/settings', Settings2],
] as const

function Interface() {
  const initial = useApi<Settings>('/settings')
  const [updated, setUpdated] = useState<Settings>()
  const [open, setOpen] = useState(false)
  const [notice, setNotice] = useState('')
  const [locked, setLocked] = useState(false)
  const [accessError, setAccessError] = useState(false)
  const [signingIn, setSigningIn] = useState(false)
  const preferences = updated ?? initial.data ?? { language: 'en', theme: 'light', threshold: null }
  const lang = preferences.language
  const t = (key: Key) => translate(lang, key)
  useEffect(() => {
    const interceptor = api.interceptors.response.use(undefined, error => {
      if (error.response?.status === 401) setLocked(true)
      return Promise.reject(error)
    })
    return () => api.interceptors.response.eject(interceptor)
  }, [])
  async function unlock(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setAccessError(false)
    setSigningIn(true)
    try {
      await api.post('/access', { password: new FormData(event.currentTarget).get('password') })
      setLocked(false)
      await client.invalidateQueries()
    } catch { setAccessError(true) }
    finally { setSigningIn(false) }
  }
  async function save(value: Settings) {
    try {
      const response = await api.patch<Settings>('/settings', value)
      setUpdated(response.data)
      setNotice(translate(value.language, 'saved'))
    } catch {
      setNotice(t('error'))
      throw new Error('Settings could not be saved.')
    }
  }
  useEffect(() => {
    const media = window.matchMedia('(prefers-color-scheme: dark)')
    const apply = () => {
      document.documentElement.dataset.theme = preferences.theme === 'system' ? (media.matches ? 'dark' : 'light') : preferences.theme
      document.documentElement.lang = lang === 'ur' ? 'ur-Latn' : 'en'
    }
    apply()
    media.addEventListener('change', apply)
    return () => media.removeEventListener('change', apply)
  }, [preferences.theme, lang])
  useEffect(() => {
    if (!notice) return
    const timer = window.setTimeout(() => setNotice(''), 3500)
    return () => window.clearTimeout(timer)
  }, [notice])
  if (locked) return <main><form className="panel details" onSubmit={unlock}>
    <h1>AgriVision AI</h1>
    <label>{t('accessKey')}<input name="password" type="password" required autoComplete="current-password" /></label>
    <button className="button primary" disabled={signingIn}>{t(signingIn ? 'loading' : 'unlock')}</button>
    {accessError && <Notice>{t('accessError')}</Notice>}
  </form></main>
  return <Preferences.Provider value={{ lang, preferences, save }}>
    <div className="shell">
      {open && <button className="scrim" aria-label={t('cancel')} onClick={() => setOpen(false)} />}
      <aside className={'sidebar ' + (open ? 'opened' : '')}>
        <Link className="brand" to="/" onClick={() => setOpen(false)}><span className="brand-mark"><Sprout size={24} /></span><span>AgriVision <b>AI</b></span></Link>
        {[nav.slice(0, 4), nav.slice(4)].map((group, index) => <nav key={index} aria-label={t(index ? 'insights' : 'workspace')}>
          <div className="nav-caption">{t(index ? 'insights' : 'workspace')}</div>
          {group.map(([key, to, Icon]) => <NavLink key={to} to={to} end={to === '/'} onClick={() => setOpen(false)}><Icon size={18} />{t(key)}</NavLink>)}
        </nav>)}
        <div className="privacy"><ShieldCheck size={19} /><span>{t(hostedBackend ? 'hosted' : 'local')}<small>{t(hostedBackend ? 'remoteStorage' : 'private')}</small></span></div>
      </aside>
      <section className="workspace">
        <header className="topbar">
          <div className="breadcrumb"><button className="icon-button menu" aria-label={t('workspace')} onClick={() => setOpen(!open)}><Menu size={20} /></button><Leaf size={17} /> {t('workspace')} <ChevronRight size={14} /> <strong>AgriVision AI</strong></div>
          <select aria-label={t('language')} value={lang} onChange={event => void save({ ...preferences, language: event.target.value as Lang }).catch(() => {})}><option value="en">English</option><option value="ur">Roman Urdu</option></select>
        </header>
        <main>
          <Routes>
            <Route index element={<Dashboard />} /><Route path="scan" element={<NewScan />} />
            <Route path="history" element={<HistoryPage />} /><Route path="scans/:id" element={<ResultPage />} />
            <Route path="analytics" element={<Dashboard detailed />} /><Route path="diseases" element={<Encyclopedia />} />
            <Route path="assistant" element={<Assistant />} /><Route path="settings" element={<SettingsPage />} />
            <Route path="*" element={<Link to="/">{t('dashboard')}</Link>} />
          </Routes>
          <footer><span>AgriVision AI</span><span>Detect Early. Protect Crops. Grow Smarter.</span></footer>
        </main>
      </section>
    </div>
    {notice && <div className="toast" role="status">{notice}</div>}
  </Preferences.Provider>
}

export function Heading({ title, text, action }: { title: string; text?: string; action?: ReactNode }) {
  return <div className="heading"><div><h1>{title}</h1>{text && <p>{text}</p>}</div>{action}</div>
}
export function Notice({ children }: { children: ReactNode }) {
  return <div className="notice" role="status"><CircleAlert size={19} /><span>{children}</span></div>
}
export function Busy() {
  const { t } = useLanguage()
  return <div className="skeleton" role="status"><span className="sr-only">{t('loading')}</span></div>
}
export function Badge({ status }: { status: Scan['status'] }) {
  const { t } = useLanguage()
  return <span className={'badge ' + status}><i />{t(status)}</span>
}

function Chart({ title, data, area }: { title: string; data?: Record<string, number>; area?: boolean }) {
  const { t } = useLanguage()
  const rows = Object.entries(data || {}).map(([name, count]) => ({ name, count }))
  return <section className="panel chart"><h2>{title}</h2>
    {rows.length ? <ResponsiveContainer width="100%" height={205}>
      {area ? <AreaChart data={rows}><CartesianGrid vertical={false} stroke="var(--border)" /><XAxis dataKey="name" tick={{ fontSize: 11 }} /><YAxis allowDecimals={false} tick={{ fontSize: 11 }} width={35} /><Tooltip /><Area type="monotone" dataKey="count" stroke="#218761" fill="#71c39f" fillOpacity={0.25} /></AreaChart>
      : <BarChart data={rows}><CartesianGrid vertical={false} stroke="var(--border)" /><XAxis dataKey="name" tick={{ fontSize: 11 }} /><YAxis allowDecimals={false} tick={{ fontSize: 11 }} width={35} /><Tooltip /><Bar dataKey="count" fill="#218761" radius={[5, 5, 0, 0]} /></BarChart>}
    </ResponsiveContainer> : <div className="empty-chart"><BarChart3 size={25} />{t('chartEmpty')}</div>}
  </section>
}

function Dashboard({ detailed = false }: { detailed?: boolean }) {
  const { t } = useLanguage()
  const [filters, setFilters] = useState({ start: '', end: '', field: '' })
  const analytics = useApi<Analytics>('/analytics?' + params(filters))
  const model = useApi<Model>('/model')
  const scans = useApi<Scan[]>('/scans?limit=5', !detailed)
  const data = analytics.data
  const ready = model.data?.ready
  const stats = [
    ['total', data?.total, ScanLine, 'mint'], ['healthy', data ? data.status.healthy ?? 0 : undefined, Leaf, 'mint'],
    ['diseased', data ? data.status.diseased ?? 0 : undefined, Activity, 'rose'],
    ['uncertain', data ? data.status.uncertain ?? 0 : undefined, CircleAlert, 'amber'],
    ['unsupported', data ? data.status.unsupported ?? 0 : undefined, CircleAlert, 'amber'],
  ] as const
  return <>
    <Heading title={t(detailed ? 'analytics' : 'welcome')} text={t(detailed ? 'analyticsHelp' : 'intro')} action={<Link className="button primary" to="/scan"><ScanLine size={17} />{t('scan')}</Link>} />
    {detailed ? <div className="panel filters">{(['start', 'end', 'field'] as const).map(key => <label key={key}>{t(key)}<input type={key === 'field' ? 'text' : 'date'} value={filters[key]} onChange={e => setFilters({ ...filters, [key]: e.target.value })} /></label>)}</div>
    : <section className="model-card"><span className="model-icon"><FlaskConical size={23} /></span><div><h2>{t('status')}</h2><p>{ready ? model.data?.architecture + ' · ' + model.data?.version : t(model.isPending ? 'checks' : model.isError ? 'error' : 'install')}</p></div><Link to="/settings" className={'model-pill ' + (ready ? 'active' : '')}><i />{t(ready ? 'ready' : model.isPending ? 'checks' : 'offline')}<ChevronRight size={15} /></Link></section>}
    {analytics.isError && <Notice>{t('error')}</Notice>}
    {analytics.isPending ? <Busy /> : <div className="stats">
      {stats.map(([label, value, Icon, tone]) => <section className="panel stat" key={label}><span className={'stat-icon ' + tone}><Icon size={19} /></span><div><span>{t(label)}</span><strong>{value ?? '—'}</strong></div></section>)}
    </div>}
    <div className="charts"><Chart title={t('activity')} data={data?.activity} area /><Chart title={t('distribution')} data={data?.crops} /></div>
    {detailed ? <><div className="charts"><Chart title={t('diseaseDistribution')} data={data?.diseases} /><Chart title={t('confidence')} data={data?.confidence} /></div><section className="panel"><h2>{t('avg')}</h2><p>{data?.average_ms == null ? '—' : Math.round(data.average_ms) + ' ms'}</p></section></>
      : <div className="charts lower"><section className="panel"><div className="panel-heading"><h2>{t('recent')}</h2><Link to="/history">{t('view')} <ArrowRight size={15} /></Link></div>
      {scans.isPending ? <Busy /> : scans.isError ? <Notice>{t('error')}</Notice> : scans.data?.length ? scans.data.map(scan => <Link className="scan-row" key={scan.id} to={'/scans/' + scan.id}><img src={scanImage(scan.id)} alt="" /><strong>{scan.name}</strong><Badge status={scan.status} /></Link>) : <div className="empty-chart small"><History size={23} />{t('empty')}</div>}</section>
      <section className="panel"><h2>{t('supported')}</h2>{model.data?.classes.length ? <div className="chips">{[...new Set(model.data.classes.map(item => item.crop))].map(crop => <span key={crop}><Leaf size={14} />{crop}</span>)}</div> : <p>{t('offline')}</p>}</section></div>}
    {!detailed && !!Object.keys(data?.diseases ?? {}).length && <Chart title={t('diseaseDistribution')} data={data?.diseases} />}
  </>
}

function NewScan() {
  const { t, lang } = useLanguage()
  const model = useApi<Model>('/model')
  const navigate = useNavigate()
  const cache = useQueryClient()
  const [file, setFile] = useState<File>()
  const [preview, setPreview] = useState('')
  const [error, setError] = useState<Key>()
  const [drag, setDrag] = useState(false)
  const [camera, setCamera] = useState<MediaStream>()
  const [cameraPending, setCameraPending] = useState(false)
  const alive = useRef(true)
  const video = useRef<HTMLVideoElement>(null)
  const input = useRef<HTMLInputElement>(null)
  const mutation = useMutation({
    mutationFn: async (body: FormData) => (await api.post<Scan>('/scans', body)).data,
    onSuccess: scan => { void cache.invalidateQueries(); navigate('/scans/' + scan.id) },
  })
  const response = mutation.error && 'response' in mutation.error
    ? mutation.error.response as { status?: number; data?: { detail?: string } } | undefined
    : undefined
  const submitError = response?.status === 422 || response?.status === 413
    ? t('unsupported') + ' · ' + (lang === 'en' && response.data?.detail || t('invalid'))
    : t('error')
  useEffect(() => {
    alive.current = true
    return () => { alive.current = false }
  }, [])
  useEffect(() => {
    if (!file) { setPreview(''); return }
    const url = URL.createObjectURL(file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])
  useEffect(() => {
    if (camera && video.current) video.current.srcObject = camera
    return () => camera?.getTracks().forEach(track => track.stop())
  }, [camera])
  function select(candidate?: File) {
    setError(undefined)
    mutation.reset()
    if (!candidate) { setFile(undefined); return }
    if (!/^(image\/(jpeg|png|webp))$/.test(candidate.type) || candidate.size > 8 * 1024 * 1024) {
      setFile(undefined); setError('invalid'); return
    }
    setFile(candidate)
    setCamera(undefined)
  }
  async function startCamera() {
    setCameraPending(true)
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' }, audio: false })
      if (alive.current) { setCamera(stream); setError(undefined) }
      else stream.getTracks().forEach(track => track.stop())
    } catch { if (alive.current) setError('camError') }
    finally { if (alive.current) setCameraPending(false) }
  }
  function capture() {
    if (!video.current?.videoWidth) return
    const canvas = document.createElement('canvas')
    canvas.width = video.current.videoWidth
    canvas.height = video.current.videoHeight
    canvas.getContext('2d')?.drawImage(video.current, 0, 0)
    canvas.toBlob(blob => { if (blob) select(new File([blob], 'leaf.jpg', { type: blob.type })) }, 'image/jpeg', 0.93)
  }
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!file) return
    const body = new FormData(event.currentTarget)
    body.set('image', file)
    mutation.mutate(body)
  }
  return <><Heading title={t('scan')} text={t('guide')} />{model.isError ? <Notice>{t('error')}</Notice> : !model.data?.ready && !model.isPending && <Notice>{t('install')}</Notice>}
    <form className="scan-form" onSubmit={submit}>
      <section className="panel"><h2>{t('upload')}</h2>
        <input ref={input} className="sr-only" tabIndex={-1} aria-label={t('upload')} type="file" accept="image/jpeg,image/png,image/webp" onChange={e => { select(e.target.files?.[0]); e.target.value = '' }} />
        <div className={'dropzone ' + (drag ? 'dragging' : '')} onDragOver={e => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)} onDrop={e => { e.preventDefault(); setDrag(false); select(e.dataTransfer.files[0]) }}>
          {camera ? <video ref={video} autoPlay playsInline muted /> : preview ? <img src={preview} alt={file?.name} onError={() => setError('invalid')} onLoad={e => {
            const { naturalWidth, naturalHeight } = e.currentTarget
            if (Math.min(naturalWidth, naturalHeight) < 96 || naturalWidth * naturalHeight > 16_000_000) setError('size')
          }} /> : <button type="button" onClick={() => input.current?.click()}><CloudUpload size={36} /><strong>{t('drop')}</strong><span>{t('formats')}</span></button>}
        </div>
        <div className="actions">
          {camera ? <><button className="button primary" type="button" onClick={capture}><Camera size={16} />{t('capture')}</button><button className="button" type="button" onClick={() => setCamera(undefined)}><X size={16} />{t('cancel')}</button></>
          : <><button className="button" type="button" disabled={cameraPending} onClick={() => void startCamera()}><Camera size={16} />{t(cameraPending ? 'loading' : 'camera')}</button>
          {file && <button className="button" type="button" onClick={() => select()}><X size={16} />{t('remove')}</button>}</>}
        </div>
        {error && <Notice>{t(error)}</Notice>}
      </section>
      <section className="panel details"><h2>{t('optional')}</h2>
        <label>{t('crop')}<select name="crop_hint"><option value="">{t('auto')}</option>{[...new Set(model.data?.classes.map(item => item.crop))].map(crop => <option key={crop}>{crop}</option>)}</select></label>
        <label>{t('field')}<input name="field" maxLength={120} /></label>
        <label>{t('notes')}<textarea name="notes" maxLength={2000} rows={4} /></label>
        <button className="button primary" disabled={!file || !model.data?.ready || mutation.isPending || error === 'invalid' || error === 'size'}><ImagePlus size={17} />{t(mutation.isPending ? 'loading' : 'analyze')}</button>
        {mutation.isError && <Notice>{submitError}</Notice>}
      </section>
    </form>
  </>
}

export function App() {
  return <QueryClientProvider client={client}><BrowserRouter><Interface /></BrowserRouter></QueryClientProvider>
}

