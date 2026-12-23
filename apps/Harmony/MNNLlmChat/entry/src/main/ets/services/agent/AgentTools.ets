// Executes agent tool calls, ported from iOS AgentTools.swift (PR#5132).
// Network tools fetch pages over plain HTTPS; the model never leaves the device.
import http from '@ohos.net.http';
import { AgentCall } from './AgentTypes';

const UA = 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 '
  + '(KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1';
const MAX_SEARCH = 5;
const MAX_PAGE_CHARS = 3000;

interface SearchHit {
  text: string;
  url: string;
}

function tagClose(name: string): string {
  return '<' + '/' + name + '>';
}

function matches(pattern: string, text: string, flags?: string): string[][] {
  const f = flags ?? 'i';
  // 'g' is required: without it exec() keeps returning the first match forever.
  const re = new RegExp(pattern, f.indexOf('g') >= 0 ? f : f + 'g');
  const out: string[][] = [];
  let m: RegExpExecArray | null = re.exec(text);
  while (m !== null) {
    const g: string[] = [];
    for (let i = 0; i < m.length; i++) g.push(m[i] ?? '');
    out.push(g);
    if (m[0].length === 0) re.lastIndex++;
    m = re.exec(text);
  }
  return out;
}

function replaceAll(pattern: string, text: string, template: string, flags?: string): string {
  return text.replace(new RegExp(pattern, flags ?? 'gi'), template);
}

function decodeEntities(text: string): string {
  let r = text;
  const pairs: string[][] = [['&amp;', '&'], ['&lt;', '<'], ['&gt;', '>'], ['&quot;', '"'], ['&#39;', "'"],
    ['&#x27;', "'"], ['&nbsp;', ' '], ['&ensp;', ' '], ['&emsp;', ' ']];
  for (const p of pairs) r = r.split(p[0]).join(p[1]);
  return r;
}

function plainText(html: string, keepNewlines: boolean): string {
  let text = replaceAll('<[^>]+>', html, ' ');
  text = decodeEntities(text);
  if (keepNewlines) {
    text = replaceAll('[ \\t\\r\\f\\u00a0]+', text, ' ');
    text = replaceAll('\\n\\s*\\n+', text, '\n');
    text = replaceAll(' *\\n *', text, '\n');
  } else {
    text = replaceAll('\\s+', text, ' ');
  }
  return text.trim();
}

function removeBlocks(html: string, tags: string[]): string {
  let r = html;
  for (const t of tags) r = replaceAll('<' + t + '\\b[\\s\\S]*?' + tagClose(t), r, ' ');
  return r;
}

function attribute(name: string, attrs: string): string | undefined {
  const m = matches('\\b' + name + '\\s*=\\s*(?:"([^"]*)"|\'([^\']*)\')', attrs);
  if (m.length === 0) return undefined;
  const v = m[0][1].length > 0 ? m[0][1] : m[0][2];
  return v.length > 0 ? v : undefined;
}

function registrableName(host: string): string {
  const parts = host.split('.');
  return parts.length >= 2 ? parts[parts.length - 2] : host;
}

function hostOf(url: string): string | undefined {
  const m = matches('^https?://([^/]+)', url);
  return m.length > 0 ? m[0][1].toLowerCase() : undefined;
}

export class AgentTools {
  static async execute(call: AgentCall): Promise<string> {
    try {
      switch (call.tool) {
        case 'get_current_time': return AgentTools.currentTime();
        case 'calculator': return AgentTools.calculate(call.query ?? call.content ?? '');
        case 'web_search': return await AgentTools.webSearch(call.query ?? call.url ?? '');
        case 'browser_url': return await AgentTools.readPage(call.url ?? call.query ?? '');
        default: return '[TOOL_ERROR] Unknown tool "' + call.type
          + '". Available: get_current_time, web_search, browser_url, calculator, save_memory.';
      }
    } catch (e) {
      const msg = (e as Error).message ?? 'error';
      return '[TOOL_ERROR] ' + call.tool + ' failed: ' + msg;
    }
  }

  static currentTime(): string {
    const now = new Date();
    const pad = (n: number): string => (n < 10 ? '0' + n : '' + n);
    const datetime = now.getFullYear() + '-' + pad(now.getMonth() + 1) + '-' + pad(now.getDate())
      + ' ' + pad(now.getHours()) + ':' + pad(now.getMinutes()) + ':' + pad(now.getSeconds());
    const days = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'];
    return '[TIME_RESULT]\ndatetime: ' + datetime + '\nweekday: ' + days[now.getDay()]
      + '\ntimezone: ' + 'local';
  }

  private static async fetch(url: string): Promise<string> {
    const req = http.createHttp();
    try {
      const resp = await req.request(url, {
        method: http.RequestMethod.GET,
        header: {
          'User-Agent': UA,
          'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
          'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8'
        } as Record<string, string>,
        connectTimeout: 10000,
        readTimeout: 15000
      });
      if (resp.responseCode >= 400) throw new Error('HTTP ' + resp.responseCode);
      return typeof resp.result === 'string' ? resp.result as string : JSON.stringify(resp.result);
    } finally {
      req.destroy();
    }
  }

  static async webSearch(query: string): Promise<string> {
    const trimmed = query.trim();
    if (trimmed.length === 0) return '[SEARCH_ERROR] Empty query.';
    const encoded = encodeURIComponent(trimmed);
    const engines: string[][] = [
      ['Sogou', 'https://m.sogou.com/web/searchList.jsp?keyword=' + encoded],
      ['360', 'https://m.so.com/s?q=' + encoded],
      ['Bing', 'https://www.bing.com/search?q=' + encoded]
    ];
    let lastError = 'No search results were returned.';
    for (const eng of engines) {
      try {
        const html = await AgentTools.fetch(eng[1]);
        const hits = AgentTools.searchHits(html, eng[1]);
        if (hits.length >= 2) {
          const lines: string[] = ['[SEARCH_RESULT]', 'query: ' + trimmed, 'source: ' + eng[0]];
          for (let i = 0; i < Math.min(hits.length, MAX_SEARCH); i++) {
            lines.push((i + 1) + '. ' + hits[i].text);
            lines.push('   url: ' + hits[i].url);
          }
          return lines.join('\n');
        }
      } catch (e) {
        lastError = (e as Error).message ?? 'error';
      }
    }
    return '[SEARCH_ERROR] ' + lastError;
  }

  static searchHits(html: string, base: string): SearchHit[] {
    const page = removeBlocks(html, ['script', 'style', 'noscript']);
    const baseHost = hostOf(base);
    const engineDomain = baseHost !== undefined ? registrableName(baseHost) : '';
    const order: string[] = [];
    const texts = new Map<string, string[]>();
    for (const anchor of matches('<a\\b([^>]*)>([\\s\\S]*?)' + tagClose('a'), page)) {
      if (anchor.length < 3) continue;
      const href = attribute('href', anchor[1]);
      if (href === undefined) continue;
      const text = plainText(anchor[2], false);
      if (text.length < 8) continue;
      const dest = AgentTools.destinationURL(decodeEntities(href), anchor[1], base);
      if (dest === undefined) continue;
      const host = hostOf(dest);
      if (host === undefined) continue;
      if (engineDomain.length > 0 && host.indexOf(engineDomain) >= 0) continue;
      if (!texts.has(dest)) {
        order.push(dest);
        texts.set(dest, []);
      }
      const list = texts.get(dest)!;
      if (list.indexOf(text) < 0) list.push(text);
    }
    const out: SearchHit[] = [];
    for (const url of order) {
      const parts = texts.get(url)!;
      if (parts.length === 0) continue;
      out.push({ text: parts.join(' — ').slice(0, 240), url });
    }
    return out;
  }

  private static destinationURL(href: string, attrs: string, base: string): string | undefined {
    for (const name of ['mu', 'data-url', 'data-mdurl']) {
      const v = attribute(name, attrs);
      if (v !== undefined && v.startsWith('http')) return v;
    }
    const q = matches('[?&](?:url|u|target)=([^&]+)', href);
    if (q.length > 0) {
      const v = decodeURIComponent(q[0][1]);
      if (v.startsWith('http')) return v;
    }
    if (href.startsWith('http://') || href.startsWith('https://')) return href;
    if (href.startsWith('/')) {
      const m = matches('^(https?://[^/]+)', base);
      if (m.length > 0) return m[0][1] + href;
    }
    return undefined;
  }

  static async readPage(raw: string): Promise<string> {
    let text = raw.trim();
    const lower = text.toLowerCase();
    if (!lower.startsWith('http://') && !lower.startsWith('https://')) text = 'https://' + text;
    const host = hostOf(text);
    if (host === undefined || host.length === 0) return '[BROWSE_ERROR] Invalid URL; only http/https pages are supported.';
    const html = await AgentTools.fetch(text);
    const titleM = matches('<title[^>]*>([\\s\\S]*?)' + tagClose('title'), html);
    const title = titleM.length > 0 ? plainText(titleM[0][1], false) : '';
    const body = AgentTools.readableText(html);
    if (body.length === 0) return '[BROWSE_ERROR] Page content could not be read.';
    return '[BROWSE_RESULT]\nurl: ' + text + '\n' + (title.length > 0 ? 'title: ' + title + '\n' : '')
      + 'text:\n' + body.slice(0, MAX_PAGE_CHARS);
  }

  static readableText(html: string): string {
    const bodyM = matches('<body[^>]*>([\\s\\S]*?)' + tagClose('body'), html);
    let cleaned = bodyM.length > 0 ? bodyM[0][1] : html;
    cleaned = removeBlocks(cleaned, ['script', 'style', 'noscript', 'svg', 'nav', 'footer', 'header']);
    cleaned = replaceAll('<br\\s*/?>', cleaned, '\n');
    cleaned = replaceAll(tagClose('p') + '|' + tagClose('div') + '|' + tagClose('li') + '|' + tagClose('tr')
      + '|' + tagClose('h1') + '|' + tagClose('h2') + '|' + tagClose('h3')
      + '|' + tagClose('h4') + '|' + tagClose('h5') + '|' + tagClose('h6')
      + '|' + tagClose('section') + '|' + tagClose('article') + '|' + tagClose('table'), cleaned, '\n');
    return plainText(cleaned, true);
  }

  // ---- search query refinement ----
  static containsCJK(text: string): boolean {
    for (const ch of text) {
      const c = ch.codePointAt(0)!;
      if ((c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF)) return true;
    }
    return false;
  }

  static coreText(request: string): string {
    const fillers = ['请帮我', '帮我', '帮忙', '麻烦', '请你', '请', '联网', '上网', '网上', '搜索一下', '搜一下',
      '搜索', '查一下', '查一查', '查查', '查询', '看一下', '看下', '告诉我', '一下', '能不能', '可以'];
    let text = request;
    for (const f of fillers) text = text.split(f).join(' ');
    text = text.replace(/[^\p{L}\p{N}\s]/gu, ' ');
    const words = text.split(/\s+/).filter((w) => w.length > 0);
    return words.join(' ').slice(0, 30).trim();
  }

  static refinedQuery(query: string, request: string): string {
    const model = query.trim();
    if (!AgentTools.containsCJK(request)) return model;
    const core = AgentTools.coreText(request);
    if (core.length === 0) return model;
    const englishFillers = ['what', 'is', 'it', 'the', 'a', 'an', 'of', 'for', 'to', 'in', 'and',
      'does', 'do', 'how', 'about', 'are', 'which', 'who', 'me', 'please'];
    if (!AgentTools.containsCJK(model)) {
      const extra = model.split(/\s+/).filter((w) => w.length > 0
        && englishFillers.indexOf(w.toLowerCase()) < 0 && core.toLowerCase().indexOf(w.toLowerCase()) < 0).slice(0, 4);
      return [core].concat(extra).join(' ');
    }
    const missing = core.split(/\s+/).filter((w) => w.length >= 2 && !AgentTools.containsCJK(w)
      && model.toLowerCase().indexOf(w.toLowerCase()) < 0).slice(0, 3);
    return [model].concat(missing).join(' ');
  }

  // ---- calculator ----
  static normalizeExpression(text: string): string {
    let s = text;
    const latex: string[][] = [['\\*', '*'], ['\\times', '*'], ['\\cdot', '*'], ['\\div', '/'],
      ['\\left', ''], ['\\right', ''], ['\\(', ''], ['\\)', ''], ['$', ''], ['`', '']];
    for (const p of latex) s = s.split(p[0]).join(p[1]);
    s = s.replace(/\\frac\{([^{}]*)\}\{([^{}]*)\}/g, '(($1)/($2))');
    const uni: string[][] = [['×', '*'], ['✕', '*'], ['÷', '/'], ['（', '('], ['）', ')'], ['－', '-'],
      ['＋', '+'], ['**', '^'], ['π', 'pi'], ['−', '-'], ['＝', '='], ['　', ' ']];
    for (const p of uni) s = s.split(p[0]).join(p[1]);
    const eq = s.indexOf('=');
    if (eq >= 0) s = s.slice(0, eq);
    s = s.replace(/(?<=\d),(?=\d{3}\b)/g, '');
    return s.trim();
  }

  static formatNumber(value: number): string {
    if (value === Math.round(value) && Math.abs(value) < 1e15) return value.toFixed(0);
    let text = value.toFixed(10);
    while (text.endsWith('0')) text = text.slice(0, text.length - 1);
    if (text.endsWith('.')) text = text.slice(0, text.length - 1);
    return text;
  }

  static calculate(expression: string): string {
    const normalized = AgentTools.normalizeExpression(expression);
    if (normalized.length === 0) return '[CALC_ERROR] Empty expression.';
    const parser = new ArithmeticParser(normalized);
    const value = parser.parse();
    if (value === undefined || !isFinite(value)) {
      return '[CALC_ERROR] ' + (parser.error ?? 'Invalid expression') + ' Expression: ' + normalized
        + '. Write plain arithmetic such as 225.83*7.12.';
    }
    return '[CALC_RESULT]\nexpression: ' + normalized + '\nresult: ' + AgentTools.formatNumber(value);
  }

  static correctArithmetic(text: string): string {
    const number = '\\d[\\d,]*(?:\\.\\d+)?';
    const operand = '\\(?\\s*' + number + '\\s*\\)?%?';
    const pattern = '(' + operand + '(?:\\s*[×xX*÷/+\\-]\\s*' + operand + ')+)\\s*(?:=|≈|约等于|约为|约)\\s*\\**\\s*[$¥￥]?\\s*('
      + number + ')(?!\\s*[×xX*÷/+\\-]?\\s*\\d)(?!\\s*[×xX*÷/])';
    let result = text;
    // Collect matches with indices so repeated identical expressions are each
    // corrected at their own occurrence (string replace would hit the first).
    const re = new RegExp(pattern, 'g');
    const hits: number[][] = [];
    const strs: string[][] = [];
    let m: RegExpExecArray | null = re.exec(text);
    while (m !== null) {
      hits.push([m.index, m[0].length]);
      strs.push([m[0], m[1], m[2]]);
      if (m[0].length === 0) re.lastIndex++;
      m = re.exec(text);
    }
    for (let i = hits.length - 1; i >= 0; i--) {
      const full = strs[i][0];
      const expression = strs[i][1];
      const claimedStr = strs[i][2];
      if (/^\d{4}-\d{1,2}-\d{1,2}$/.test(expression)) continue;
      const claimed = parseFloat(claimedStr.split(',').join(''));
      const output = AgentTools.calculate(expression);
      if (!output.startsWith('[CALC_RESULT]')) continue;
      const line = output.split('\n').find((l) => l.startsWith('result: '));
      if (line === undefined) continue;
      const correct = parseFloat(line.slice(8));
      const tolerance = Math.max(0.011, Math.abs(correct) * 0.002);
      if (Math.abs(claimed - correct) <= tolerance) continue;
      const rounded = Math.round(correct * 100) / 100;
      const off = full.lastIndexOf(claimedStr);
      if (off < 0) continue;
      const newFull = full.slice(0, off) + AgentTools.formatNumber(rounded) + full.slice(off + claimedStr.length);
      const idx = hits[i][0];
      result = result.slice(0, idx) + newFull + result.slice(idx + hits[i][1]);
    }
    return result;
  }
}

/** Hand-written arithmetic parser (models write malformed input; no eval). */
class ArithmeticParser {
  private chars: string[];
  private index: number = 0;
  private depth: number = 0;
  error?: string;

  constructor(text: string) {
    this.chars = Array.from(text);
  }

  parse(): number | undefined {
    const value = this.expression();
    this.skipSpaces();
    if (value === undefined) return undefined;
    if (this.index !== this.chars.length) {
      this.error = 'Unexpected "' + this.chars[this.index] + '".';
      return undefined;
    }
    return value;
  }

  private skipSpaces(): void {
    while (this.index < this.chars.length && /\s/.test(this.chars[this.index])) this.index++;
  }

  private peek(): string | undefined {
    this.skipSpaces();
    return this.index < this.chars.length ? this.chars[this.index] : undefined;
  }

  private fail(msg: string): undefined {
    this.error = msg;
    return undefined;
  }

  private expression(): number | undefined {
    let value = this.term();
    if (value === undefined) return undefined;
    let op = this.peek();
    while (op === '+' || op === '-') {
      this.index++;
      const rhs = this.term();
      if (rhs === undefined) return undefined;
      value = op === '+' ? value + rhs : value - rhs;
      op = this.peek();
    }
    return value;
  }

  private term(): number | undefined {
    let value = this.power();
    if (value === undefined) return undefined;
    let op = this.peek();
    while (op === '*' || op === '/' || op === '%') {
      this.index++;
      const rhs = this.power();
      if (rhs === undefined) return undefined;
      if (op === '*') value *= rhs;
      else if (op === '/') value /= rhs;
      else value %= rhs;
      op = this.peek();
    }
    return value;
  }

  private power(): number | undefined {
    const base = this.unary();
    if (base === undefined) return undefined;
    if (this.peek() === '^') {
      this.index++;
      const exp = this.power();
      if (exp === undefined) return undefined;
      return Math.pow(base, exp);
    }
    return base;
  }

  private unary(): number | undefined {
    const p = this.peek();
    if (p === '-') {
      this.index++;
      const v = this.unary();
      return v === undefined ? undefined : -v;
    }
    if (p === '+') {
      this.index++;
      return this.unary();
    }
    return this.primary();
  }

  private primary(): number | undefined {
    const ch = this.peek();
    if (ch === undefined) return this.fail('The expression ends too early.');
    if (ch === '(') {
      this.depth++;
      if (this.depth >= 64) return this.fail('Too deeply nested.');
      this.index++;
      const value = this.expression();
      if (value === undefined) return undefined;
      if (this.peek() !== ')') return this.fail('Missing ")".');
      this.index++;
      this.depth--;
      return this.percent(value);
    }
    if (/[0-9.]/.test(ch)) {
      const start = this.index;
      while (this.index < this.chars.length && /[0-9.]/.test(this.chars[this.index])) this.index++;
      if (this.index < this.chars.length && (this.chars[this.index] === 'e' || this.chars[this.index] === 'E')
        && this.index + 1 < this.chars.length && /[0-9+\-]/.test(this.chars[this.index + 1])) {
        this.index += 2;
        while (this.index < this.chars.length && /[0-9]/.test(this.chars[this.index])) this.index++;
      }
      const value = parseFloat(this.chars.slice(start, this.index).join(''));
      if (isNaN(value)) return this.fail('Bad number.');
      return this.percent(value);
    }
    if (/[a-zA-Z]/.test(ch)) {
      const start = this.index;
      while (this.index < this.chars.length && /[a-zA-Z]/.test(this.chars[this.index])) this.index++;
      const name = this.chars.slice(start, this.index).join('').toLowerCase();
      if (name === 'pi') return Math.PI;
      if (name === 'e') return Math.E;
      if (this.peek() !== '(') return this.fail('Unknown name "' + name + '".');
      const arg = this.primary();
      if (arg === undefined) return undefined;
      switch (name) {
        case 'sqrt': return Math.sqrt(arg);
        case 'abs': return Math.abs(arg);
        case 'round': return Math.round(arg);
        case 'floor': return Math.floor(arg);
        case 'ceil': return Math.ceil(arg);
        case 'ln': return Math.log(arg);
        case 'log': return Math.log10(arg);
        default: return this.fail('Unknown function "' + name + '".');
      }
    }
    return this.fail('Unexpected "' + ch + '".');
  }

  private percent(value: number): number | undefined {
    if (this.peek() !== '%') return value;
    let look = this.index + 1;
    while (look < this.chars.length && /\s/.test(this.chars[look])) look++;
    if (look < this.chars.length && (/[0-9.(]/.test(this.chars[look]))) return value;
    this.index++;
    return value / 100;
  }
}
