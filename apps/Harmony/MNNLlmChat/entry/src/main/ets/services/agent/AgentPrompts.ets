// Agent system prompts, ported from iOS AgentPrompts.swift (PR#5132).
import { AgentMemory, AgentSkill } from './AgentTypes';

const TOOLS_OPEN = '<' + 'tools>';
const TOOLS_CLOSE = '<' + '/tools>';
const TC_OPEN = '<' + 'tool_call>';
const TC_CLOSE = '<' + '/tool_call>';
const FUNC_OPEN_EX = '<' + 'function=example_function_name>';
const FUNC_CLOSE = '<' + '/function>';
const PARAM_OPEN_EX = '<' + 'parameter=example_parameter_1>';
const PARAM_CLOSE = '<' + '/parameter>';
const IMP_OPEN = '<' + 'IMPORTANT>';
const IMP_CLOSE = '<' + '/IMPORTANT>';
const TR_OPEN = '<' + 'tool_response>';
const TR_CLOSE = '<' + '/tool_response>';

const TOOL_SCHEMAS: string[] = [
  '{"type":"function","function":{"name":"web_search","description":"Search the web. Returns result titles, snippets and URLs.","parameters":{"type":"object","properties":{"query":{"type":"string","description":"Search keywords"}},"required":["query"]}}}',
  '{"type":"function","function":{"name":"browser_url","description":"Read the text of a web page from the search results.","parameters":{"type":"object","properties":{"url":{"type":"string","description":"The number of a search result (for example 2), or a URL copied from the search results"}},"required":["url"]}}}',
  '{"type":"function","function":{"name":"get_current_time","description":"Get the exact local date, time and weekday.","parameters":{"type":"object","properties":{}}}}',
  '{"type":"function","function":{"name":"calculator","description":"Evaluate an arithmetic expression exactly. Supports + - * / % ^, parentheses, sqrt, round, abs.","parameters":{"type":"object","properties":{"expression":{"type":"string","description":"For example 225.83*7.12"}},"required":["expression"]}}}',
  '{"type":"function","function":{"name":"save_memory","description":"Save a lasting fact or preference about the user for future conversations.","parameters":{"type":"object","properties":{"content":{"type":"string","description":"The fact or preference, as a short sentence"}},"required":["content"]}}}'
];

function dateLine(): string {
  const now = new Date();
  const pad = (n: number): string => (n < 10 ? '0' + n : '' + n);
  const days = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'];
  return now.getFullYear() + '-' + pad(now.getMonth() + 1) + '-' + pad(now.getDate()) + ' ' + days[now.getDay()];
}

function thirdPerson(text: string): string {
  let r = text;
  const pairs: string[][] = [['我的', '用户的'], ['我是', '用户是'], ['我喜欢', '用户喜欢'], ['我', '用户']];
  for (const p of pairs) r = r.split(p[0]).join(p[1]);
  if (r.toLowerCase().startsWith('i ')) r = 'The user ' + r.slice(2);
  return r;
}

function memoryBlock(memories: AgentMemory[]): string[] {
  if (memories.length === 0) return [];
  const lines: string[] = ['# About the user (always take this into account in your answers)'];
  let used = 0;
  for (const m of memories) {
    used += m.content.length;
    if (used > 1200) break;
    lines.push('- ' + thirdPerson(m.content));
  }
  lines.push('');
  return lines;
}

export class AgentPrompts {
  static systemPrompt(memories: AgentMemory[], skills: AgentSkill[]): string {
    const lines: string[] = memoryBlock(memories).concat([
      '# Tools', '', 'You have access to the following functions:', '', TOOLS_OPEN
    ]).concat(TOOL_SCHEMAS).concat([
      TOOLS_CLOSE, '',
      'If you choose to call a function ONLY reply in the following format with NO suffix:', '',
      TC_OPEN, FUNC_OPEN_EX, PARAM_OPEN_EX, 'value_1', PARAM_CLOSE, FUNC_CLOSE, TC_CLOSE, '',
      IMP_OPEN, 'Reminder:',
      '- Function calls MUST follow the specified format: an inner <function name="...">' + FUNC_CLOSE
        + ' block must be nested within ' + TC_OPEN + TC_CLOSE + ' XML tags',
      '- Required parameters MUST be specified',
      '- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls',
      IMP_CLOSE, '',
      "You are MNN Chat's assistant, running on the user's phone.",
      "Today's date is " + dateLine() + '. For the current time, call get_current_time.',
      'Call web_search for anything about today or recent events (weather, news, prices, scores), for facts you are not sure about, and whenever the user asks you to search or look something up. Do not guess such information.',
      'For any calculation beyond trivial whole-number arithmetic (decimals, percentages, currency or unit conversions), call calculator instead of computing in your head, and use its result exactly.',
      "Do not call functions for today's date or weekday, or common knowledge you are sure about; answer those directly.",
      'After you receive ' + TR_OPEN + ', answer in the user\'s language based on it, or call another function if needed.',
      'When the user asks you to remember something, or states a lasting preference or fact about themselves, call save_memory, then reply briefly.'
    ]);
    if (skills.length > 0) {
      lines.push('');
      lines.push('Saved procedures that match this request:');
      for (const s of skills.slice(0, 3)) lines.push('- ' + s.name + ': ' + s.actionTemplate);
    }
    return lines.join('\n');
  }

  static answerSystemPrompt(memories: AgentMemory[]): string {
    const lines: string[] = memoryBlock(memories).concat([
      "You are MNN Chat's assistant, running on the user's phone. Today's date is " + dateLine() + '.',
      'Answer the user\'s question in the user\'s language, using the ' + TR_OPEN + ' results in this conversation.',
      'If the results do not contain the answer, say so briefly and give your best answer.'
    ]);
    return lines.join('\n');
  }

  static requestWithMemories(request: string, memories: AgentMemory[]): string {
    if (memories.length === 0) return request;
    const notes = memories.slice(0, 8).map((m) => thirdPerson(m.content)).join('；');
    return request + '\n\n（回答时请参考已知的用户信息：' + notes + '）';
  }

  static matchingSkills(skills: AgentSkill[], request: string): AgentSkill[] {
    const text = request.toLowerCase();
    return skills.filter((s) => s.triggers.some((t) => t.length > 0 && text.indexOf(t.toLowerCase()) >= 0));
  }

  static toolResultsMessage(observations: string[], remainingCalls: number): string {
    let message = observations.map((o) => TR_OPEN + '\n' + o + '\n' + TR_CLOSE).join('\n');
    message += remainingCalls > 0
      ? '\nAnswer the user\'s question now in the user\'s language based on these results, or call another function only if it is really needed. If the answer needs a conversion or calculation, call calculator first.'
      : '\nNo more function calls are available. Answer the user\'s question now in the user\'s language based on these results.';
    return message;
  }

  static finalAnswerMessage(): string {
    return 'No more function calls are available. Answer the user\'s question now in the '
      + "user's language, using the tool responses above.";
  }
}
