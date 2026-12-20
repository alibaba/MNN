// Tolerant parser for agent output, ported from iOS AgentProtocol.swift (PR#5132).
// Accepts strict object, fenced block, object in prose, bare tool object/array,
// system_calls as object or JSON string, JSON nested in reply, native tool_call XML/JSON.
import { AgentCall, AgentResponse, AgentSkill, MemoryUpdate } from './AgentTypes';

const THINK_OPEN = '<' + 'think>';
const THINK_CLOSE = '<' + '/think>';
const TC_OPEN = '<' + 'tool_call>';
const TC_CLOSE = '<' + '/tool_call>';
const PARAM_CLOSE = '<' + '/parameter>';
const FUNC_CLOSE = '<' + '/function>';

const TOOL_TYPES: string[] = ['get_current_time', 'web_search', 'browser_url', 'browse_url', 'web_browse',
  'open_url', 'read_url', 'search', 'current_time', 'time', 'save_memory', 'remember', 'memory_update',
  'add_memory', 'calculator', 'calculate', 'calc', 'math', 'compute'];

function isToolType(t: string): boolean {
  return TOOL_TYPES.indexOf(t) >= 0;
}

function asRecord(o: Object | undefined): Record<string, Object> | undefined {
  if (o === undefined || o === null) return undefined;
  if (typeof o === 'object' && !Array.isArray(o)) return o as Record<string, Object>;
  return undefined;
}

function asArray(o: Object | undefined): Object[] | undefined {
  if (o === undefined || o === null) return undefined;
  if (Array.isArray(o)) return o as Object[];
  return undefined;
}

function asString(o: Object | undefined): string | undefined {
  if (typeof o === 'string') {
    const t = (o as string).trim();
    return t.length > 0 ? t : undefined;
  }
  return undefined;
}

function captures(pattern: string, text: string, flags?: string): string[][] {
  const f = flags ?? '';
  // 'g' is required: without it exec() keeps returning the first match forever.
  const re = new RegExp(pattern, f.indexOf('g') >= 0 ? f : f + 'g');
  const out: string[][] = [];
  let m: RegExpExecArray | null = re.exec(text);
  while (m !== null) {
    const groups: string[] = [];
    for (let i = 1; i < m.length; i++) groups.push(m[i] ?? '');
    out.push(groups);
    if (m[0].length === 0) re.lastIndex++;
    m = re.exec(text);
  }
  return out;
}

function firstCapture(pattern: string, text: string): string | undefined {
  const c = captures(pattern, text);
  return c.length > 0 ? c[0][0] : undefined;
}

export class AgentOutputParser {
  static stripThinking(text: string): string {
    let result = text;
    while (true) {
      const open = result.indexOf(THINK_OPEN);
      if (open < 0) break;
      const close = result.indexOf(THINK_CLOSE, open);
      if (close >= 0) result = result.slice(0, open) + result.slice(close + THINK_CLOSE.length);
      else result = result.slice(0, open);
    }
    const close = result.indexOf(THINK_CLOSE);
    if (close >= 0) result = result.slice(close + THINK_CLOSE.length);
    return result.trim();
  }

  static visibleAnswer(partial: string): string | undefined {
    let text = AgentOutputParser.stripThinking(partial);
    const tag = text.indexOf(TC_OPEN);
    if (tag >= 0) text = text.slice(0, tag);
    const trimmed = text.trim();
    if (trimmed.length === 0 || trimmed.startsWith('{') || trimmed.startsWith('[') || trimmed.startsWith('`')
      || TC_OPEN.startsWith(trimmed) || partial.indexOf(TC_OPEN) >= 0) return undefined;
    return trimmed;
  }

  static parse(text: string): AgentResponse | undefined {
    const cleaned = AgentOutputParser.stripThinking(text);
    const tagged = AgentOutputParser.parseToolCallTags(cleaned);
    if (tagged !== undefined) return tagged;
    const cands = AgentOutputParser.candidates(cleaned);
    for (const candidate of cands) {
      let response = AgentOutputParser.parseCandidate(candidate);
      if (response === undefined) continue;
      if (response.calls.length === 0 && response.reply !== undefined) {
        const nested = AgentOutputParser.parseNested(response.reply);
        if (nested !== undefined) response = nested;
      }
      if (!response.isEmpty) {
        if ((response.reply ?? '').length === 0 && response.calls.length === 0 && candidate !== cleaned) {
          const prose = cleaned.replace(candidate, '').replace(/```json/g, '').replace(/```/g, '').trim();
          if (prose.length > 0) response.reply = prose;
        }
        return response;
      }
    }
    return undefined;
  }

  static parseToolCallTags(text: string): AgentResponse | undefined {
    if (text.indexOf(TC_OPEN) < 0 && text.indexOf('<function=') < 0) return undefined;
    const calls: AgentCall[] = [];
    let blocks: string[] = text.split(TC_OPEN).slice(1).map((b) => b.split(TC_CLOSE)[0]);
    if (blocks.length === 0) blocks = [text];
    const paramRe = '<parameter=([^>\\s]+)\\s*>([\\s\\S]*?)(?:' + PARAM_CLOSE + '|(?=<parameter=)|(?=' + FUNC_CLOSE + ')|$)';
    for (const block of blocks) {
      const fn = firstCapture('<function=([^>\\s]+)\\s*>', block);
      if (fn !== undefined) {
        const call = new AgentCall(fn);
        let other: string | undefined;
        for (const pair of captures(paramRe, block)) {
          const value = pair[1].trim();
          const key = pair[0].toLowerCase();
          if (key === 'query' || key === 'q' || key === 'keyword' || key === 'keywords'
            || key === 'expression' || key === 'expr' || key === 'formula' || key === 'input') call.query = value;
          else if (key === 'url' || key === 'link') call.url = value;
          else if (key === 'content' || key === 'memory' || key === 'fact' || key === 'preference') call.content = value;
          else if (value.length > 0 && other === undefined) other = value;
        }
        if (call.query === undefined && call.url === undefined && call.content === undefined && other !== undefined) {
          if (call.tool === 'browser_url') call.url = other;
          else if (call.tool === 'save_memory') call.content = other;
          else call.query = other;
        }
        if (call.tool === 'save_memory' && call.content === undefined) call.content = call.query;
        calls.push(call);
      } else {
        const obj = AgentOutputParser.firstJSONObject(block);
        if (obj !== undefined) {
          const parsed = AgentOutputParser.parseCandidate(obj);
          if (parsed !== undefined) for (const c of parsed.calls) calls.push(c);
        }
      }
    }
    const filtered = calls.filter((c) => isToolType(c.tool) || isToolType(c.type.toLowerCase()));
    if (filtered.length === 0) return undefined;
    const r = new AgentResponse();
    r.reply = '';
    r.calls = filtered;
    return r;
  }

  private static candidates(text: string): string[] {
    const result: string[] = [text];
    for (const m of captures('```(?:json)?\\s*([\\s\\S]*?)```', text, 'i')) {
      const t = m[0].trim();
      if (t.length > 0) result.push(t);
    }
    const obj = AgentOutputParser.firstJSONObject(text);
    if (obj !== undefined) result.push(obj);
    const seen: string[] = [];
    return result.filter((s) => {
      if (s.length === 0 || seen.indexOf(s) >= 0) return false;
      seen.push(s);
      return true;
    });
  }

  static firstJSONObject(text: string): string | undefined {
    const start = text.indexOf('{');
    if (start < 0) return undefined;
    let depth = 0;
    let inString = false;
    let escaping = false;
    for (let i = start; i < text.length; i++) {
      const ch = text[i];
      if (escaping) escaping = false;
      else if (ch === '\\' && inString) escaping = true;
      else if (ch === '"') inString = !inString;
      else if (!inString) {
        if (ch === '{') depth++;
        if (ch === '}') {
          depth--;
          if (depth === 0) return text.slice(start, i + 1);
        }
      }
    }
    return undefined;
  }

  private static parseCandidate(candidate: string): AgentResponse | undefined {
    let json: Object;
    try {
      json = JSON.parse(candidate) as Object;
    } catch (e) {
      return undefined;
    }
    const arr = asArray(json);
    if (arr !== undefined) {
      const calls = AgentOutputParser.callsFromArray(arr);
      if (calls.length === 0) return undefined;
      const r = new AgentResponse();
      r.reply = '';
      r.calls = calls;
      return r;
    }
    const object = asRecord(json);
    if (object === undefined) return undefined;
    const single = AgentOutputParser.singleTool(object);
    if (single !== undefined) {
      const r = new AgentResponse();
      r.reply = '';
      r.calls = [single];
      return r;
    }
    const r = new AgentResponse();
    r.reply = asString(object['reply']) ?? asString(object['answer']);
    r.calls = AgentOutputParser.systemCalls(object['system_calls'] ?? object['tool_calls']);
    r.memoryUpdates = AgentOutputParser.memories(object['memory_updates']);
    r.skillUpdates = AgentOutputParser.skills(object['skill_updates']);
    return r;
  }

  private static parseNested(reply: string): AgentResponse | undefined {
    for (const candidate of AgentOutputParser.candidates(reply)) {
      if (candidate.indexOf('{') < 0 && candidate.indexOf('[') < 0) continue;
      const nested = AgentOutputParser.parseCandidate(candidate);
      if (nested !== undefined && !nested.isEmpty) return nested;
    }
    return undefined;
  }

  private static singleTool(object: Record<string, Object>): AgentCall | undefined {
    const wrapperKeys = ['system_calls', 'tool_calls', 'reply', 'answer', 'memory_updates', 'skill_updates'];
    for (const k of wrapperKeys) if (object[k] !== undefined) return undefined;
    const explicit = asString(object['type']) ?? asString(object['name']) ?? asString(object['tool']);
    let type: string | undefined = explicit !== undefined && isToolType(explicit.toLowerCase()) ? explicit : undefined;
    if (type === undefined) {
      if (object['url'] !== undefined) type = 'browser_url';
      else if (object['query'] !== undefined) type = 'web_search';
    }
    if (type === undefined) return undefined;
    const args = asRecord(object['arguments']) ?? asRecord(object['parameters']) ?? object;
    return new AgentCall(type,
      asString(args['query']) ?? asString(args['q']) ?? asString(args['expression']) ?? asString(args['expr']),
      asString(args['url']),
      asString(args['content']) ?? asString(args['memory']));
  }

  private static systemCalls(value: Object | undefined): AgentCall[] {
    const arr = asArray(value);
    if (arr !== undefined) return AgentOutputParser.callsFromArray(arr);
    const obj = asRecord(value);
    if (obj !== undefined) {
      const s = AgentOutputParser.singleTool(obj);
      return s !== undefined ? [s] : [];
    }
    const text = asString(value);
    if (text !== undefined) {
      const p = AgentOutputParser.parse(text);
      return p !== undefined ? p.calls : [];
    }
    return [];
  }

  private static callsFromArray(array: Object[]): AgentCall[] {
    const out: AgentCall[] = [];
    for (const element of array) {
      const obj = asRecord(element);
      if (obj !== undefined) {
        const s = AgentOutputParser.singleTool(obj);
        if (s !== undefined) out.push(s);
        continue;
      }
      const nested = asArray(element);
      if (nested !== undefined) {
        for (const c of AgentOutputParser.callsFromArray(nested)) out.push(c);
        continue;
      }
      const text = asString(element);
      if (text !== undefined) {
        const p = AgentOutputParser.parse(text);
        if (p !== undefined) for (const c of p.calls) out.push(c);
      }
    }
    return out;
  }

  private static memories(value: Object | undefined): MemoryUpdate[] {
    const arr = asArray(value);
    if (arr === undefined) return [];
    const out: MemoryUpdate[] = [];
    for (const item of arr) {
      const text = asString(item);
      if (text !== undefined) {
        const m = new MemoryUpdate();
        m.content = text;
        out.push(m);
        continue;
      }
      const obj = asRecord(item);
      if (obj !== undefined) {
        const content = asString(obj['content']) ?? asString(obj['text']);
        if (content !== undefined) {
          const m = new MemoryUpdate();
          m.content = content;
          m.category = asString(obj['category']) ?? 'general';
          out.push(m);
        }
      }
    }
    return out;
  }

  private static skills(value: Object | undefined): AgentSkill[] {
    const arr = asArray(value);
    if (arr === undefined) return [];
    const out: AgentSkill[] = [];
    for (const item of arr) {
      const obj = asRecord(item);
      if (obj === undefined) continue;
      const name = asString(obj['name']);
      const action = asString(obj['action_template']) ?? asString(obj['description']);
      if (name === undefined || action === undefined) continue;
      const skill = new AgentSkill();
      skill.name = name;
      skill.actionTemplate = action;
      const list = asArray(obj['trigger_keywords']);
      if (list !== undefined) {
        for (const t of list) {
          const s = asString(t);
          if (s !== undefined) skill.triggers.push(s);
        }
      } else {
        const text = asString(obj['trigger_keywords']);
        if (text !== undefined) {
          for (const part of text.split(/[,;，]/)) {
            const s = part.trim();
            if (s.length > 0) skill.triggers.push(s);
          }
        }
      }
      out.push(skill);
    }
    return out;
  }
}
