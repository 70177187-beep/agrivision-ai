import { useMutation, useQueryClient } from '@tanstack/react-query'
import { ArrowLeft, Download, Grid2X2, Leaf, List, ScanLine, Trash2 } from 'lucide-react'
import { useState, type FormEvent } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { api, base, hostedBackend, params, percent, scorePercent, scanImage, useApi, type CropClass, type Knowledge, type Model, type Scan, type Settings } from './api'
import { Badge, Busy, Heading, Notice, useLanguage, usePreferences } from './main'
import type { Key } from './i18n'

type Disease = CropClass & { knowledge: Knowledge | null }
const statuses = ['healthy', 'diseased', 'uncertain', 'unsupported'] as const

function KnowledgePanel({ entry }: { entry: Knowledge | null | undefined }) {
  const { t } = useLanguage()
  if (!entry) return <p>{t('missingKnowledge')}</p>
  return <div className="knowledge">
    <h3>{entry.name} {entry.scientific && <i>{entry.scientific}</i>}</h3>
    <p>{entry.description}</p>
    {([['symptoms', 'symptoms'], ['causes', 'causes'], ['risk', 'risk'], ['prevention', 'prevention'], ['next', 'management']] as const).map(([name, field]) => <div key={name}><h4>{t(name)}</h4><p>{entry[field]}</p></div>)}
    <small>{t('reviewed')} · {entry.reviewed}</small>
    <div className="sources">{entry.sources.map((url, i) => <a key={url} href={url} target="_blank" rel="noreferrer">{t('sources')} {i + 1} · {new URL(url).hostname}</a>)}</div>
  </div>
}

export function Encyclopedia() {
  const { t, lang } = useLanguage()
  const [crop, setCrop] = useState('')
  const [q, setQ] = useState('')
  const model = useApi<Model>('/model')
  const diseases = useApi<Disease[]>('/diseases?' + params({ crop, q, lang }))
  return <><Heading title={t('encyclopedia')} />
    {model.data && !model.data.ready && <Notice>{t('install')}</Notice>}
    <div className="filters panel"><label>{t('search')}<input value={q} onChange={e => setQ(e.target.value)} /></label>
      <label>{t('crop')}<select value={crop} onChange={e => setCrop(e.target.value)}><option value="">{t('all')}</option>{[...new Set(model.data?.classes.map(item => item.crop))].map(item => <option key={item}>{item}</option>)}</select></label></div>
    {diseases.isPending ? <Busy /> : diseases.isError ? <Notice>{t('error')}</Notice> : <div className="library">
      {diseases.data.map(item => <details className="panel" key={item.label}><summary><Leaf size={18} /><strong>{item.crop} · {item.knowledge?.name ?? item.disease}</strong><Badge status={item.status} /></summary><KnowledgePanel entry={item.knowledge} /></details>)}
    </div>}
  </>
}

export function HistoryPage() {
  const { t } = useLanguage()
  const [filters, setFilters] = useState({ q: '', crop: '', disease: '', status: '', order: 'newest' })
  const [offset, setOffset] = useState(0)
  const [grid, setGrid] = useState(false)
  const model = useApi<Model>('/model')
  const scans = useApi<Scan[]>('/scans?' + params({ ...filters, offset, limit: 12 }))
  function update(key: keyof typeof filters, value: string) {
    setOffset(0)
    setFilters({ ...filters, [key]: value, ...(key === 'crop' ? { disease: '' } : {}) })
  }
  return <><Heading title={t('history')} action={<Link className="button primary" to="/scan"><ScanLine size={17} />{t('scan')}</Link>} />
    <div className="panel filters">
      <label>{t('search')}<input value={filters.q} onChange={e => update('q', e.target.value)} /></label>
      <label>{t('crop')}<select value={filters.crop} onChange={e => update('crop', e.target.value)}><option value="">{t('all')}</option>{[...new Set(model.data?.classes.map(item => item.crop))].map(item => <option key={item}>{item}</option>)}</select></label>
      <label>{t('disease')}<select value={filters.disease} onChange={e => update('disease', e.target.value)}><option value="">{t('all')}</option>{[...new Set(model.data?.classes.filter(item => !filters.crop || item.crop === filters.crop).map(item => item.disease))].map(item => <option key={item}>{item}</option>)}</select></label>
      <label>{t('status')}<select value={filters.status} onChange={e => update('status', e.target.value)}><option value="">{t('all')}</option>{statuses.map(status => <option key={status} value={status}>{t(status)}</option>)}</select></label>
      <label>{t('date')}<select value={filters.order} onChange={e => update('order', e.target.value)}><option value="newest">{t('newest')}</option><option value="oldest">{t('oldest')}</option></select></label>
      <button className="button" onClick={() => setGrid(!grid)}>{grid ? <List size={17} /> : <Grid2X2 size={17} />}{t(grid ? 'list' : 'grid')}</button>
    </div>
    {scans.isPending ? <Busy /> : scans.isError ? <Notice>{t('error')}</Notice> : scans.data.length ? <div className={grid ? 'scan-grid' : 'panel'}>
      {scans.data.map(scan => <Link className={grid ? 'panel grid-scan' : 'scan-row'} key={scan.id} to={'/scans/' + scan.id}><img src={scanImage(scan.id)} alt="" /><strong>{scan.name}</strong><time>{new Date(scan.created).toLocaleDateString()}</time><Badge status={scan.status} /></Link>)}
    </div> : <div className="panel empty-chart"><ScanLine size={28} />{t('empty')}</div>}
    <div className="actions"><button className="button" disabled={!offset} onClick={() => setOffset(offset - 12)}>{t('previous')}</button><button className="button" disabled={scans.data?.length !== 12} onClick={() => setOffset(offset + 12)}>{t('more')}</button></div>
  </>
}

export function ResultPage() {
  const { id = '' } = useParams()
  const { t, lang } = useLanguage()
  const navigate = useNavigate()
  const cache = useQueryClient()
  const url = '/scans/' + id
  const scan = useApi<Scan>(url)
  const label = scan.data?.prediction?.label
  const disease = useApi<{ knowledge: Knowledge | null }>(url + '/knowledge?lang=' + lang, !!label)
  const [editing, setEditing] = useState(false)
  const [confirm, setConfirm] = useState(false)
  const [overlay, setOverlay] = useState(true)
  const [opacity, setOpacity] = useState(0.55)
  const update = useMutation({ mutationFn: (data: object) => api.patch(url, data), onSuccess: () => { setEditing(false); void cache.invalidateQueries() } })
  const deletion = useMutation({ mutationFn: () => api.delete(url), onSuccess: () => { void cache.invalidateQueries(); navigate('/history') } })
  const explanation = useMutation({ mutationFn: () => api.post(url + '/grad-cam'), onSuccess: () => void cache.invalidateQueries({ queryKey: [url] }) })
  const feedback = useMutation({ mutationFn: (correction: string) => api.post(url + '/feedback', { correction }) })
  if (scan.isPending) return <Busy />
  if (!scan.data) return <Notice>{t('error')}</Notice>
  const result = scan.data
  const error = update.isError || deletion.isError || explanation.isError || feedback.isError
  return <><Link className="back" to="/history"><ArrowLeft size={16} />{t('history')}</Link>
    <Heading title={result.name} text={new Date(result.created).toLocaleString()} action={<div className="actions"><a className="button" href={base + url + '/report?lang=' + lang}><Download size={16} />{t('report')}</a><Link className="button primary" to="/scan">{t('scan')}</Link></div>} />
    {error && <Notice>{t('error')}</Notice>}
    <div className="scan-form">
      <section className="panel"><img className="result-photo" src={scanImage(id)} alt={result.name} /></section>
      <section className="panel"><Badge status={result.status} />
        {result.prediction && <h2>{result.prediction.crop + ' · ' + result.prediction.disease}</h2>}
        {!result.prediction && <Notice>{t(result.status === 'unsupported' ? 'unsupportedHelp' : 'unsure')}</Notice>}
        <p>{result.model_version} · {Math.round(result.duration_ms)} ms</p>
        {result.prediction && <>
          <p><strong>{t(result.calibrated ? 'calibratedConfidence' : 'confidence')} · {scorePercent(result.prediction.confidence)}</strong></p>
          <h3>{t('alternatives')}</h3>
          {result.candidates.map(candidate => <div className="candidate" key={candidate.label}><span>{candidate.crop} · {candidate.disease}</span><strong>{scorePercent(candidate.confidence)}</strong><progress value={candidate.confidence} max={1} /></div>)}
        </>}
        {result.warnings.map(warning => <Notice key={warning}>{t((warning === 'confidence' ? 'confidenceWarning' : warning === 'dark' ? 'darkWarning' : warning) as Key)}</Notice>)}
      </section>
    </div>
    {label && <section className="panel"><h2>{t('knowledge')}</h2>{disease.isPending ? <Busy /> : <KnowledgePanel entry={disease.data?.knowledge} />}</section>}
    <section className="panel"><h2>{t('grad')}</h2><p>{t('camInfo')}</p>
      {result.explained ? <><div className="explain-images"><img src={scanImage(id)} alt={t('upload')} /><div><img src={overlay ? scanImage(id) : scanImage(id, true)} alt={t('grad')} />{overlay && <img className="heat-layer" style={{ opacity }} src={scanImage(id, true)} alt="" />}</div></div>
        <div className="actions"><label className="inline"><input type="checkbox" checked={overlay} onChange={e => setOverlay(e.target.checked)} />{t('overlay')}</label>
        <label className="inline">{t('opacity')}<input type="range" min="0" max="1" step="0.05" value={opacity} disabled={!overlay} onChange={e => setOpacity(Number(e.target.value))} /></label>
        <a className="button" download="grad-cam.png" href={scanImage(id, true)}><Download size={16} />{t('download')}</a></div></>
      : result.prediction ? <button className="button" disabled={explanation.isPending} onClick={() => explanation.mutate()}>{t(explanation.isPending ? 'loading' : 'generate')}</button> : <p>{t('noCam')}</p>}
    </section>
    <section className="panel"><h2>{t('edit')}</h2>
      {editing ? <form className="details" onSubmit={event => { event.preventDefault(); update.mutate(Object.fromEntries(new FormData(event.currentTarget))) }}>
        <label>{t('name')}<input name="name" defaultValue={result.name} required maxLength={120} /></label>
        <label>{t('field')}<input name="field" defaultValue={result.field} maxLength={120} /></label>
        <label>{t('notes')}<textarea name="notes" defaultValue={result.notes} maxLength={2000} /></label>
        <div className="actions"><button className="button primary" disabled={update.isPending}>{t('save')}</button><button className="button" type="button" onClick={() => setEditing(false)}>{t('cancel')}</button></div>
      </form> : <><p>{[result.field, result.notes].filter(Boolean).join(' · ')}</p><div className="actions"><button className="button" onClick={() => setEditing(true)}>{t('edit')}</button><button className="button danger" onClick={() => setConfirm(true)}><Trash2 size={16} />{t('delete')}</button></div></>}
    </section>
    <section className="panel"><form className="inline" onSubmit={event => {
      event.preventDefault()
      const form = event.currentTarget
      feedback.mutate(String(new FormData(form).get('correction')), { onSuccess: () => form.reset() })
    }}><label>{t('feedback')}<input name="correction" minLength={2} maxLength={160} required /></label><button className="button" disabled={feedback.isPending}>{t('send')}</button></form>{feedback.isSuccess && <p role="status">{t('saved')}</p>}</section>
    <Notice>{t('limit')}</Notice>
    {confirm && <dialog open aria-modal="true"><h2>{t('confirm')}</h2><div className="actions"><button className="button" autoFocus onClick={() => setConfirm(false)}>{t('cancel')}</button><button className="button danger" disabled={deletion.isPending} onClick={() => deletion.mutate()}>{t('delete')}</button></div></dialog>}
  </>
}

export function Assistant() {
  const { t, lang } = useLanguage()
  const scans = useApi<Scan[]>('/scans?limit=50')
  const [messages, setMessages] = useState<{ question: string; text: string; sources: string[] }[]>([])
  const ask = useMutation({
    mutationFn: async (data: { question: string; scan_id: string | null }) => (await api.post<{ text: string; sources: string[] }>('/assistant', { ...data, language: lang })).data,
    onSuccess: (answer, data) => setMessages(items => [...items, { question: data.question, ...answer }]),
  })
  return <><Heading title={t('assistant')} text={t('askInfo')} />
    <section className="panel conversation" aria-live="polite">{messages.map((message, index) => <article key={index}><h3>{message.question}</h3><p>{message.text}</p>{message.sources.map(url => <a key={url} href={url} target="_blank" rel="noreferrer">{new URL(url).hostname}</a>)}</article>)}</section>
    <form className="panel details" onSubmit={event => {
      event.preventDefault()
      const form = event.currentTarget
      const data = new FormData(form)
      ask.mutate({ question: String(data.get('question')), scan_id: String(data.get('scan') ?? '') || null }, { onSuccess: () => { const input = form.elements.namedItem('question'); if (input instanceof HTMLInputElement) input.value = '' } })
    }}><label>{t('ask')}<input name="question" minLength={2} maxLength={500} required /></label><label>{t('history')}<select name="scan"><option value="">{t('noScan')}</option>{scans.data?.map(scan => <option key={scan.id} value={scan.id}>{scan.name}</option>)}</select></label><button className="button primary" disabled={ask.isPending}>{t(ask.isPending ? 'loading' : 'send')}</button>{ask.isError && <Notice>{t('error')}</Notice>}</form>
  </>
}

export function SettingsPage() {
  const { t } = useLanguage()
  const { preferences, save } = usePreferences()
  const model = useApi<Model>('/model')
  const evaluation = model.data?.evaluation
  const [pending, setPending] = useState(false)
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const data = new FormData(event.currentTarget)
    setPending(true)
    try {
      await save({ language: data.get('language') as Settings['language'], theme: data.get('theme') as Settings['theme'], threshold: data.get('threshold') === '' ? null : Number(data.get('threshold')) })
    } catch { /* The preferences provider announces save failures. */ }
    finally { setPending(false) }
  }
  return <><Heading title={t('settings')} text={t(hostedBackend ? 'remoteStorage' : 'private')} />
    <form className="panel details" key={JSON.stringify(preferences)} onSubmit={submit}>
      <label>{t('language')}<select name="language" defaultValue={preferences.language}><option value="en">English</option><option value="ur">Roman Urdu</option></select></label>
      <label>{t('theme')}<select name="theme" defaultValue={preferences.theme}>{(['light', 'dark', 'system'] as const).map(theme => <option key={theme} value={theme}>{t(theme)}</option>)}</select></label>
      <label>{t('threshold')}<input type="number" name="threshold" min="0" max="1" step="0.01" placeholder={t('default')} defaultValue={preferences.threshold ?? ''} /></label>
      <button className="button primary" disabled={pending}>{t(pending ? 'loading' : 'save')}</button>
    </form>
    <section className="panel"><h2>{t('status')}</h2>{model.isPending ? <Busy /> : model.isError ? <Notice>{t('error')}</Notice>
      : model.data.ready ? <><p>{model.data.architecture} · {model.data.version} · {model.data.dataset}</p><div className="chips">{model.data.classes.map(item => <span key={item.label}>{item.crop} · {item.disease}</span>)}</div></> : <Notice>{t('install')}</Notice>}</section>
    <section className="panel"><h2>{t('performance')}</h2>{evaluation ? <><p>{t('testNote')}</p>
      <dl className="metrics">
        <div><dt>{t('countMetric')}</dt><dd>{evaluation.examples.toLocaleString()}</dd></div>
        <div><dt>{t('accuracyMetric')}</dt><dd>{percent(evaluation.accuracy)}</dd></div>
        {evaluation.top3_accuracy != null && <div><dt>{t('topThreeMetric')}</dt><dd>{percent(evaluation.top3_accuracy)}</dd></div>}
        {evaluation.macro_f1 != null && <div><dt>Macro F1</dt><dd>{evaluation.macro_f1.toFixed(3)}</dd></div>}
      </dl></> : <p>{t('noEvaluation')}</p>}
      {model.data?.external_evaluation && <p>{t('externalEvaluation')} · {model.data.external_evaluation.source} · {t('acceptedMetric')} {model.data.external_evaluation.accepted}/{model.data.external_evaluation.examples}</p>}
    </section>
  </>
}

