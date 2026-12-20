// Multi-pass agent loop, ported from iOS LLMChatViewModel+Agent.swift (PR#5132).
// The model may request tools as JSON / tool_call XML; the app executes them and
// feeds observations back until the model answers. Keeps ChatPage thin.
import { NativeChatMessage, NativeGenerateResult } from '../GenerationCoordinator';
import { AgentBudget, AgentCall, AgentResponse, AgentSkill, ToolKind, ToolStatus, ToolStep } from './AgentTypes';
import { AgentOutputParser } from './AgentOutputParser';
import { AgentPrompts } from './AgentPrompts';
import { AgentStore } from './AgentStore';
import { AgentTools } from './AgentTools';
import { ReasoningParser } from '../ReasoningParser';
import { tr } from '../I18n';

export interface AgentHooks {
  generate: (messages: NativeChatMessage[], onChunk: (chunk: string) => void) => Promise<NativeGenerateResult>;
  isCurrent: () => boolean;
  show: (answer: string, thinking: string, steps: ToolStep[]) => void;
}

export interface AgentOutcome {
  answer: string;
  thinking: string;
  steps: ToolStep[];
  stopped: boolean;
  failure: string;
  lastResult?: NativeGenerateResult;
}

function kindOf(tool: string): ToolKind {
  switch (tool) {
    case 'web_search': return ToolKind.SEARCH;
    case 'browser_url': return ToolKind.BROWSE;
    case 'get_current_time': return ToolKind.TIME;
    case 'save_memory': return ToolKind.MEMORY;
    case 'calculator': return ToolKind.CALCULATE;
    default: return ToolKind.OTHER;
  }
}

function titleOf(call: AgentCall): string {
  switch (call.tool) {
    case 'web_search': return tr('联网搜索');
    case 'browser_url': return tr('阅读网页');
    case 'get_current_time': return tr('查询时间');
    case 'save_memory': return tr('保存记忆');
    case 'calculator': return tr('计算');
    default: return call.type;
  }
}

function hostsIn(text: string): string[] {
  const out: string[] = [];
  const re = new RegExp('https?://([^/\\s]+)', 'gi');
  let m: RegExpExecArray | null = re.exec(text);
  while (m !== null) {
    let h = m[1].toLowerCase();
    if (h.startsWith('www.')) h = h.slice(4);
    if (out.indexOf(h) < 0) out.push(h);
    m = re.exec(text);
  }
  return out;
}

function isKnown(url: string, hosts: string[]): boolean {
  const withScheme = url.toLowerCase().startsWith('http') ? url : 'https://' + url;
  const hs = hostsIn(withScheme);
  if (hs.length === 0) return false;
  return hosts.indexOf(hs[0]) >= 0;
}

function resultNumber(text: string): number | undefined {
  const digits = text.replace(/[ [\]()#结果第条.。]/g, '');
  const n = parseInt(digits, 10);
  return isNaN(n) ? undefined : n;
}

function summaryOf(obs: string): string {
  if (obs.startsWith('[SEARCH_RESULT]')) {
    const n = obs.split('\n').filter((l) => /^\d+\. /.test(l)).length;
    return tr('搜索到 ') + n + tr(' 条结果');
  }
  if (obs.startsWith('[BROWSE_RESULT]')) {
    const t = obs.split('\n').find((l) => l.startsWith('title: '));
    return t !== undefined ? t.slice(7, 47) : tr('网页内容');
  }
  if (obs.startsWith('[CALC_RESULT]')) {
    const r = obs.split('\n').find((l) => l.startsWith('result: '));
    return r !== undefined ? '= ' + r.slice(8) : '';
  }
  if (obs.startsWith('[CALC_ERROR]')) return tr('计算错误');
  if (obs.startsWith('[TIME_RESULT]')) {
    const d = obs.split('\n').find((l) => l.startsWith('datetime: '));
    return d !== undefined ? d.slice(10) : '';
  }
  if (obs.startsWith('[SEARCH_ERROR]')) return tr('无搜索结果');
  if (obs.startsWith('[BROWSE_ERROR]')) return tr('网页无法访问');
  return obs.slice(0, 80);
}

function explicitMemory(request: string): string | undefined {
  const text = request.trim();
  const lower = text.toLowerCase();
  const markers = ['请记住', '记住', '记一下', '请记得', '记得', '以后', '今后', '从现在起', 'remember', 'from now on'];
  if (!markers.some((m) => lower.indexOf(m) >= 0)) return undefined;
  let content = text;
  for (const prefix of ['请记住', '记住', '记一下', '请记得', '记得', 'remember that', 'remember']) {
    if (content.toLowerCase().startsWith(prefix)) {
      content = content.slice(prefix.length);
      break;
    }
  }
  content = content.replace(/^[ ：:，,。.\s]+/, '');
  if (content.length < 2) return undefined;
  return content.slice(0, AgentStore.maxMemoryLength);
}

export class AgentRunner {
  static async run(request: string, history: NativeChatMessage[], hooks: AgentHooks): Promise<AgentOutcome> {
    const store = AgentStore.getInstance();
    const memories = await store.allMemories();
    const skills = AgentPrompts.matchingSkills(await store.allSkills(), request);
    const toolSystem = AgentPrompts.systemPrompt(memories, skills);
    const answerSystem = AgentPrompts.answerSystemPrompt(memories);
    // Memories live in the system prompt only; appending them to the user turn
    // derails small on-device models (they answer the memory instead of the task).
    const modelRequest = request;
    const exchange: NativeChatMessage[] = [];
    const thoughts: string[] = [];
    const steps: ToolStep[] = [];
    let answer = '';
    let liveThinking = '';
    let stopped = false;
    let failure = '';
    let lastResult: NativeGenerateResult | undefined;
    const budget = new AgentBudget();
    let toolCalls = 0;
    let pageReads = 0;
    const seen: string[] = [];
    const knownHosts = hostsIn(request + '\n' + history.filter((m) => m.role === 'user').map((m) => m.content).join('\n'));
    let searched = false;
    let resultURLs: string[] = [];
    let finalOnly = false;

    const show = (): void => {
      const thinking = thoughts.concat([liveThinking]).filter((t) => t.length > 0).join('\n\n');
      hooks.show(answer, thinking, steps);
    };

    for (let pass = 1; pass <= budget.maxPasses + 2; pass++) {
      console.info('[agent] pass=' + pass + ' finalOnly=' + finalOnly);
      if (!hooks.isCurrent()) {
        stopped = true;
        break;
      }
      const system = finalOnly ? answerSystem : toolSystem;
      const sysMsg: NativeChatMessage = { role: 'system', content: system };
      const userMsg: NativeChatMessage = { role: 'user', content: modelRequest };
      const messages: NativeChatMessage[] = [sysMsg]
        .concat(history)
        .concat([userMsg])
        .concat(exchange);
      if (finalOnly) {
        const finalMsg: NativeChatMessage = { role: 'user', content: AgentPrompts.finalAnswerMessage() };
        messages.push(finalMsg);
      }

      let passText = '';
      let pendingIndex: number | undefined;
      const result = await hooks.generate(messages, (chunk: string) => {
        passText += chunk;
        const parsed = ReasoningParser.parse(passText);
        liveThinking = parsed.reasoning;
        const visible = AgentOutputParser.visibleAnswer(parsed.answer);
        if (visible !== undefined) {
          answer = visible;
        } else if (parsed.answer.indexOf('<' + 'tool_call') >= 0 || parsed.answer.startsWith('{')) {
          if (pendingIndex === undefined) {
            answer = '';
            const s = new ToolStep();
            s.kind = ToolKind.OTHER;
            s.title = tr('准备工具调用');
            steps.push(s);
            pendingIndex = steps.length - 1;
          }
        }
        show();
      });
      lastResult = result;
      if (pendingIndex !== undefined) steps.splice(pendingIndex, 1);
      if (liveThinking.length > 0) thoughts.push(liveThinking);
      liveThinking = '';
      if (result.canceled || !hooks.isCurrent()) {
        stopped = true;
        break;
      }
      const rawText = result.text || passText;
      if (rawText.startsWith('Error:')) {
        failure = rawText;
        break;
      }
      const parsedPass = ReasoningParser.parse(rawText);
      const output = parsedPass.answer.length > 0 ? parsedPass.answer : rawText;
      const parsed: AgentResponse | undefined = AgentOutputParser.parse(output);
      if (parsed !== undefined) {
        for (const mu of parsed.memoryUpdates) await store.addMemory(mu.content, mu.category);
        for (const sk of parsed.skillUpdates) await store.saveSkill(sk);
      }
      const calls = finalOnly ? [] : (parsed !== undefined ? parsed.calls : []);
      console.info('[agent] pass=' + pass + ' calls=' + calls.length + ' outLen=' + output.length);
      if (calls.length === 0) {
        answer = parsed !== undefined ? (parsed.reply ?? output.trim()) : output.trim();
        break;
      }

      answer = '';
      const observations: string[] = [];
      for (const call0 of calls) {
        if (!hooks.isCurrent()) break;
        const call = call0;
        if (call.tool === 'web_search') {
          const q = (call.query ?? '').trim();
          call.query = q.length === 0 ? AgentTools.coreText(request) : AgentTools.refinedQuery(q, request);
        }
        if (call.tool === 'save_memory') {
          const content = (call.content ?? call.query ?? '').trim();
          const step = new ToolStep();
          step.kind = ToolKind.MEMORY;
          step.title = titleOf(call);
          step.detail = content;
          if (content.length === 0 || seen.indexOf('memory:' + content) >= 0) {
            step.status = ToolStatus.SKIPPED;
            step.result = tr('重复');
          } else {
            seen.push('memory:' + content);
            await store.addMemory(content, 'preference');
            step.status = ToolStatus.DONE;
            step.result = tr('已保存');
            observations.push('[MEMORY_SAVED] ' + content);
          }
          steps.push(step);
          show();
          continue;
        }
        if (call.tool === 'browser_url') {
          const num = resultNumber(call.url ?? call.query ?? '');
          if (num !== undefined && num >= 1 && num <= resultURLs.length) call.url = resultURLs[num - 1];
          if (!isKnown(call.url ?? call.query ?? '', knownHosts)) {
            if (searched) {
              const url = call.url ?? call.query ?? '';
              const step = new ToolStep();
              step.kind = ToolKind.BROWSE;
              step.title = titleOf(call);
              step.detail = url;
              step.status = ToolStatus.SKIPPED;
              step.result = tr('非搜索结果链接');
              steps.push(step);
              show();
              const choices = resultURLs.map((u, i) => (i + 1) + '. ' + u).join('\n');
              observations.push('[TOOL_ERROR] ' + url + ' is not in the search results, so it was not opened. '
                + 'To read a page, call browser_url with the number of one of these results:\n' + choices
                + '\nOr answer from the search results.');
              continue;
            }
            call.type = 'web_search';
            call.query = request;
            call.url = undefined;
          }
        }
        const detail = call.query ?? call.url ?? '';
        const step = new ToolStep();
        step.kind = kindOf(call.tool);
        step.title = titleOf(call);
        step.detail = detail;
        const key = call.tool + ':' + detail.toLowerCase();
        if (seen.indexOf(key) >= 0) {
          step.status = ToolStatus.SKIPPED;
          step.result = tr('重复');
          steps.push(step);
          show();
          continue;
        }
        if (toolCalls >= budget.maxToolCalls || (call.tool === 'browser_url' && pageReads >= budget.maxPageReads)) {
          step.status = ToolStatus.SKIPPED;
          step.result = tr('超出预算');
          steps.push(step);
          show();
          continue;
        }
        seen.push(key);
        toolCalls++;
        if (call.tool === 'browser_url') pageReads++;
        steps.push(step);
        const index = steps.length - 1;
        show();
        const observation = await AgentTools.execute(call);
        if (!hooks.isCurrent()) break;
        const failed = observation.startsWith('[TOOL_ERROR]') || observation.startsWith('[SEARCH_ERROR]')
          || observation.startsWith('[CALC_ERROR]') || observation.startsWith('[BROWSE_ERROR]');
        steps[index].status = failed ? ToolStatus.FAILED : ToolStatus.DONE;
        steps[index].result = summaryOf(observation);
        if (call.tool === 'web_search') {
          searched = true;
          for (const h of hostsIn(observation)) if (knownHosts.indexOf(h) < 0) knownHosts.push(h);
          const urls = observation.split('\n').filter((l) => l.trim().startsWith('url: '))
            .map((l) => l.trim().slice(5));
          if (urls.length > 0) resultURLs = urls;
        }
        show();
        observations.push(observation);
      }
      if (!hooks.isCurrent()) {
        stopped = true;
        break;
      }
      exchange.push({ role: 'assistant', content: output });
      if (observations.length === 0) {
        finalOnly = true;
        continue;
      }
      exchange.push({ role: 'user', content: AgentPrompts.toolResultsMessage(observations, budget.maxToolCalls - toolCalls) });
      if (pass === budget.maxPasses) finalOnly = true;
    }

    if (!stopped && !steps.some((s) => s.kind === ToolKind.MEMORY)) {
      const mem = explicitMemory(request);
      if (mem !== undefined) {
        await store.addMemory(mem, 'preference');
        const step = new ToolStep();
        step.kind = ToolKind.MEMORY;
        step.title = tr('保存记忆');
        step.detail = mem;
        step.status = ToolStatus.DONE;
        step.result = tr('已保存');
        steps.push(step);
      }
    }
    for (const s of steps) if (s.status === ToolStatus.RUNNING) s.status = ToolStatus.FAILED;
    // Never leak a raw tool_call block as the final answer; keep prose before it.
    const tcIdx = answer.indexOf('<' + 'tool_call');
    if (tcIdx >= 0) {
      answer = AgentOutputParser.visibleAnswer(answer.slice(0, tcIdx)) ?? '';
    }
    if (answer.length > 0) answer = AgentTools.correctArithmetic(answer);
    if (failure.length > 0 && answer.length === 0) answer = failure;
    if (answer.length === 0 && !stopped) answer = tr('未生成回答');
    const thinking = thoughts.filter((t) => t.length > 0).join('\n\n');
    return { answer, thinking, steps, stopped, failure, lastResult };
  }
}
