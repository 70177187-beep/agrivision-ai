import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { Badge, Heading } from './main'
import { params, percent, scorePercent } from './api'
import { strings, translate, type Key } from './i18n'

describe('AgriVision interface', () => {
  it('renders the uncertain state and primary heading', () => {
    expect(renderToStaticMarkup(<Badge status="uncertain" />)).toContain('Uncertain')
    expect(renderToStaticMarkup(<Heading title={translate('ur', 'welcome')} />)).toContain('Fasal ki sehat')
    expect(renderToStaticMarkup(<Badge status="unsupported" />)).toContain('Unsupported or invalid image')
    expect(renderToStaticMarkup(<Badge status="diseased" />)).toContain('Possible disease')
  })
  it('has both language strings for each message', () => {
    for (const key of Object.keys(strings) as Key[]) {
      expect(translate('en', key)).toBeTruthy()
      expect(translate('ur', key)).toBeTruthy()
    }
  })
  it('encodes search parameters and formats fractional scores', () => {
    expect(params({ q: 'field & 1', crop: '', offset: 0 })).toBe('q=field+%26+1&offset=0')
    expect(percent(0.811)).toBe('81.1%')
    expect(scorePercent(0.99999)).toBe('<100%')
    expect(percent(1)).toBe('100%')
  })
})

