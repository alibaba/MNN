// Agent data types, ported from iOS PR#5132 (apps/iOS/MNNChatCore/.../Chat/Agent).

export enum ToolKind {
  SEARCH = 'search',
  BROWSE = 'browse',
  TIME = 'time',
  MEMORY = 'memory',
  CALCULATE = 'calculate',
  OTHER = 'other'
}

export enum ToolStatus {
  RUNNING = 'running',
  DONE = 'done',
  FAILED = 'failed',
  SKIPPED = 'skipped'
}

/** One tool request from the model (an entry of system_calls / tool_call). */
export class AgentCall {
  type: string = '';
  query?: string;
  url?: string;
  content?: string;

  constructor(type: string, query?: string, url?: string, content?: string) {
    this.type = type;
    this.query = query;
    this.url = url;
    this.content = content;
  }

  /** Normalized tool name; model aliases folded together. */
  get tool(): string {
    const t = this.type.trim().toLowerCase();
    switch (t) {
      case 'browser_url': case 'browse_url': case 'web_browse': case 'open_url': case 'read_url':
        return 'browser_url';
      case 'web_search': case 'search':
        return 'web_search';
      case 'get_current_time': case 'current_time': case 'time':
        return 'get_current_time';
      case 'save_memory': case 'remember': case 'memory_update': case 'add_memory':
        return 'save_memory';
      case 'calculator': case 'calculate': case 'calc': case 'math': case 'compute':
        return 'calculator';
      default:
        return t;
    }
  }
}

export class MemoryUpdate {
  content: string = '';
  category: string = 'general';
}

export class AgentSkill {
  name: string = '';
  triggers: string[] = [];
  actionTemplate: string = '';
}

export class AgentMemory {
  content: string = '';
  category: string = 'fact';
  updatedAt: number = 0;
}

/** A parsed model turn: final reply, tool requests, or both. */
export class AgentResponse {
  reply?: string;
  calls: AgentCall[] = [];
  memoryUpdates: MemoryUpdate[] = [];
  skillUpdates: AgentSkill[] = [];

  get isEmpty(): boolean {
    return (this.reply ?? '').length === 0 && this.calls.length === 0
      && this.memoryUpdates.length === 0 && this.skillUpdates.length === 0;
  }
}

/** One user-visible tool step rendered in the tool panel. */
export class ToolStep {
  kind: ToolKind = ToolKind.OTHER;
  title: string = '';
  detail: string = '';
  status: ToolStatus = ToolStatus.RUNNING;
  result: string = '';
}

/** Limits for one agent request, sized for on-device models. */
export class AgentBudget {
  maxPasses: number = 3;
  maxToolCalls: number = 6;
  maxPageReads: number = 4;
}
