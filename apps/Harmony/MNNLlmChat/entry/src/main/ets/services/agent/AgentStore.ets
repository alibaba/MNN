// Agent memory/skill persistence, ported from iOS AgentStore.swift (PR#5132).
// iOS uses SQLite; here we persist JSON lists via SettingsStore preferences
// (bounded to maxMemories/maxSkills, shared across agent conversations).
import { SettingsStore } from '../SettingsStore';
import { AgentMemory, AgentSkill, ToolStep } from './AgentTypes';

const MEMORIES_KEY = 'agent_memories';
const SKILLS_KEY = 'agent_skills';

export class AgentStore {
  private static instance: AgentStore = new AgentStore();
  static readonly maxMemories = 30;
  static readonly maxSkills = 30;
  static readonly maxMemoryLength = 168;
  static readonly maxSkillLength = 350;

  private memories: AgentMemory[] = [];
  private skills: AgentSkill[] = [];
  private loaded = false;

  static getInstance(): AgentStore {
    return AgentStore.instance;
  }

  private async load(): Promise<void> {
    if (this.loaded) return;
    const store = SettingsStore.getInstance();
    const mJson = await store.getString(MEMORIES_KEY, '[]');
    const sJson = await store.getString(SKILLS_KEY, '[]');
    try {
      this.memories = JSON.parse(mJson) as AgentMemory[];
    } catch (e) {
      this.memories = [];
    }
    try {
      this.skills = JSON.parse(sJson) as AgentSkill[];
    } catch (e) {
      this.skills = [];
    }
    this.loaded = true;
  }

  private async persist(): Promise<void> {
    const store = SettingsStore.getInstance();
    await store.putString(MEMORIES_KEY, JSON.stringify(this.memories));
    await store.putString(SKILLS_KEY, JSON.stringify(this.skills));
  }

  async allMemories(): Promise<AgentMemory[]> {
    await this.load();
    return this.memories.slice().sort((a, b) => b.updatedAt - a.updatedAt).slice(0, AgentStore.maxMemories);
  }

  async addMemory(content: string, category: string): Promise<void> {
    await this.load();
    const text = content.trim().slice(0, AgentStore.maxMemoryLength);
    if (text.length === 0) return;
    this.memories = this.memories.filter((m) => m.content !== text);
    const m = new AgentMemory();
    m.content = text;
    m.category = category.length > 0 ? category : 'fact';
    m.updatedAt = Date.now();
    this.memories.push(m);
    this.memories = this.memories.sort((a, b) => b.updatedAt - a.updatedAt).slice(0, AgentStore.maxMemories);
    await this.persist();
  }

  async clearMemories(): Promise<void> {
    await this.load();
    this.memories = [];
    await this.persist();
  }

  async allSkills(): Promise<AgentSkill[]> {
    await this.load();
    return this.skills.slice(0, AgentStore.maxSkills);
  }

  async saveSkill(skill: AgentSkill): Promise<void> {
    await this.load();
    const name = skill.name.trim().slice(0, 64);
    const action = skill.actionTemplate.trim().slice(0, AgentStore.maxSkillLength);
    if (name.length === 0 || action.length === 0) return;
    const triggers = skill.triggers.map((t) => t.trim()).filter((t) => t.length > 0);
    this.skills = this.skills.filter((s) => s.name !== name);
    const s = new AgentSkill();
    s.name = name;
    s.triggers = triggers;
    s.actionTemplate = action;
    this.skills.push(s);
    this.skills = this.skills.slice(0, AgentStore.maxSkills);
    await this.persist();
  }

  async clearSkills(): Promise<void> {
    await this.load();
    this.skills = [];
    await this.persist();
  }

  // Tool steps are kept per message id (preferences) so the panel survives reloads
  // without a RDB schema migration.
  async saveToolSteps(recordId: string, steps: ToolStep[]): Promise<void> {
    if (!recordId) return;
    await SettingsStore.getInstance().putString('agent_steps_' + recordId, JSON.stringify(steps));
  }

  async loadToolSteps(recordId: string): Promise<ToolStep[]> {
    if (!recordId) return [];
    const json = await SettingsStore.getInstance().getString('agent_steps_' + recordId, '[]');
    try {
      return JSON.parse(json) as ToolStep[];
    } catch (e) {
      return [];
    }
  }
}
