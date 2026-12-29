import { tr } from '../../services/I18n';
import { common, Want } from '@kit.AbilityKit';
import { promptAction } from '@kit.ArkUI';
import pasteboard from '@ohos.pasteboard';
import bundleManager from '@ohos.bundle.bundleManager';
import { ModelRepository } from '../../data/ModelRepository';
import {
  ModelRuntimeSettings,
  RuntimeBackendType,
  runtimeBackendLabel,
  RuntimeMemory,
  RuntimePrecision,
  RuntimeSamplerType
} from '../../domain/AppTypes';
import { mnnVersion } from '../../services/GenerationCoordinator';
import { AuthService } from '../../services/AuthService';
import {
  API_AUTH_ENABLED_KEY,
  API_BIND_ALL_KEY,
  API_CORS_ENABLED_KEY,
  API_CORS_ORIGINS_KEY,
  API_HTTPS_URL_KEY,
  API_TOKEN_SETTING_KEY,
  ApiServer
} from '../../services/ApiServer';
import { InfoSheet } from '../../components/InfoSheet';
import { VoiceModelsSheet } from '../../components/VoiceModelsSheet';
import { MarketAuth } from '../../services/MarketAuth';
import { privacyPolicyText } from '../../services/PrivacyPolicy';
import { StorageEntry, StorageService, StorageSnapshot } from '../../services/StorageService';
import {
  PROVIDER_MODEL_SCOPE,
  PROVIDER_MODELERS
} from '../../services/ProviderAdapters';
import {
  APP_AUDIO_REPLY_KEY,
  APP_DEFAULT_PROVIDER_KEY,
  APP_SHOW_METRICS_KEY,
  APP_STOP_DOWNLOAD_ON_CHAT_KEY,
  APP_VIDEO_FRAMES_KEY,
  APP_VIDEO_FRAME_SIZE_KEY,
  SettingsStore
} from '../../services/SettingsStore';

class MarketTokenForm {
  modelScope: string = '';
  modelers: string = '';
}

interface SettingTitleParam {
  title: string;
  value: string;
}


@Component
export struct SettingsPage {
  @Watch('onActiveModelChanged') @Link activeModelId: string;
  @Link settingsRevision: number;
  onExit: () => void = () => {};
  onOpenApi: () => void = () => {};
  onOpenDebug: () => void = () => {};
  @State private modelName: string = '';
  @Watch('onSettingsEdited') @State private settings: ModelRuntimeSettings = new ModelRuntimeSettings();
  @State private status: string = '';
  @State private error: string = '';
  @State private busy: boolean = false;
  @State private appVersion: string = '';
  @State private engineVersion: string = '';
  @State private accountLoggedIn: boolean = false;
  @State private accountLabel: string = '';
  @State private storage: StorageSnapshot = new StorageSnapshot();
  @StorageLink('showMetrics') private showMetrics: boolean = true;
  @StorageLink('audioReply') private audioReply: boolean = false;
  @State private stopDownloadsOnChat: boolean = true;
  @State private videoFrames: number = 4;
  @State private videoFrameSize: number = 320;
  @State private isDiffusion: boolean = false;
  @State private tokens: MarketTokenForm = new MarketTokenForm();
  @State private defaultProvider: string = PROVIDER_MODEL_SCOPE;
  @State private apiRunning: boolean = false;
  private loadSequence: number = 0;
  private settingsWatchSuppressed: boolean = false;
  private autoSaveTimerId: number = -1;

  private refreshAccount(): void {
    AuthService.load().then((acc) => {
      this.accountLoggedIn = acc !== undefined;
      this.accountLabel = acc !== undefined ? (acc.unionID || acc.openID).slice(0, 8) + '…' : '';
    }).catch(() => {
      this.accountLoggedIn = false;
    });
  }

  private async doHuaweiLogin(): Promise<void> {
    try {
      const context = this.getUIContext().getHostContext() as common.UIAbilityContext;
      await AuthService.login(context);
      this.refreshAccount();
    } catch (e) {
      this.error = (e as Error).message;
    }
  }

  private async doHuaweiLogout(): Promise<void> {
    await AuthService.logout();
    this.refreshAccount();
  }

  aboutToAppear(): void {
    this.loadSettings();
    this.refreshAppInfo();
    this.refreshAccount();
    this.apiRunning = ApiServer.getInstance().getStatus().running;
    SettingsStore.getInstance().getBoolean(APP_SHOW_METRICS_KEY, true).then((value: boolean) => {
      this.showMetrics = value;
    }).catch((error: Error) => {
      this.error = error.message;
    });
    SettingsStore.getInstance().getBoolean(APP_STOP_DOWNLOAD_ON_CHAT_KEY, true).then((value: boolean) => {
      this.stopDownloadsOnChat = value;
    }).catch((error: Error) => {
      this.error = error.message;
    });
    SettingsStore.getInstance().getBoolean(APP_AUDIO_REPLY_KEY, false).then((value: boolean) => {
      this.audioReply = value;
    }).catch((error: Error) => {
      this.error = error.message;
    });
    SettingsStore.getInstance().getString(APP_DEFAULT_PROVIDER_KEY, PROVIDER_MODEL_SCOPE).then((value: string) => {
      // Older installs may persist the retired overseas source; fall back to ModelScope.
      this.defaultProvider = value && value !== 'HuggingFace' ? value : PROVIDER_MODEL_SCOPE;
    }).catch((error: Error) => {
      this.error = error.message;
    });
    SettingsStore.getInstance().getNumber(APP_VIDEO_FRAMES_KEY, 4).then((value: number) => {
      this.videoFrames = value;
    }).catch((error: Error) => {
      this.error = error.message;
    });
    SettingsStore.getInstance().getNumber(APP_VIDEO_FRAME_SIZE_KEY, 320).then((value: number) => {
      this.videoFrameSize = value;
    }).catch((error: Error) => {
      this.error = error.message;
    });
    this.loadTokens();
    this.refreshStorage();
  }

  private copyTokens(): MarketTokenForm {
    const next = new MarketTokenForm();
    next.modelScope = this.tokens.modelScope;
    next.modelers = this.tokens.modelers;
    return next;
  }

  private loadTokens(): void {
    Promise.all([
      MarketAuth.getToken(PROVIDER_MODEL_SCOPE),
      MarketAuth.getToken(PROVIDER_MODELERS)
    ]).then((values: string[]) => {
      const next = new MarketTokenForm();
      next.modelScope = values[0];
      next.modelers = values[1];
      this.tokens = next;
    }).catch((error: Error) => {
      this.error = error.message;
    });
  }

  private saveTokens(): void {
    Promise.all([
      MarketAuth.saveToken(PROVIDER_MODEL_SCOPE, this.tokens.modelScope),
      MarketAuth.saveToken(PROVIDER_MODELERS, this.tokens.modelers)
    ]).then(() => {
      this.status = tr('模型市场令牌已保存');
      this.error = '';
    }).catch((error: Error) => {
      this.error = error.message;
    });
  }

  private openWebPage(url: string): void {
    const context = this.getUIContext().getHostContext() as common.UIAbilityContext;
    try {
      const want: Want = {
        action: 'ohos.want.action.viewData',
        entities: ['entity.system.browsable'],
        uri: url
      };
      context.startAbility(want).catch((error: Error) => {
        this.error = `${tr('无法打开浏览器：')}${error.message}`;
      });
    } catch (error) {
      this.error = `${tr('无法打开浏览器：')}${(error as Error).message}`;
    }
  }

  private checkForUpdate(): void {
    // Releases are delivered through AppGallery, so the check never depends on a
    // network probe (GitHub is unreachable on many domestic networks).
    const message = `${tr('当前版本 ')}${this.appVersion}\n\n` +
      tr('新版本通过华为应用市场分发，请前往应用市场检查更新。');
    this.showUpdateDialog(message);
  }

  private openAppGallery(): void {
    const context = this.getUIContext().getHostContext() as common.UIAbilityContext;
    let bundleName = 'com.alibaba.mnn.chat';
    try {
      bundleName = bundleManager.getBundleInfoForSelfSync(bundleManager.BundleFlag.GET_BUNDLE_INFO_DEFAULT).name;
    } catch (error) {
    }
    const want: Want = {
      action: 'ohos.want.action.appdetail',
      uri: `store://appgallery.huawei.com/app/detail?id=${bundleName}`
    };
    context.startAbility(want).catch(() => {
      this.openWebPage(`https://appgallery.huawei.com/app/detail?id=${bundleName}`);
    });
  }

  private async toggleApiService(on: boolean): Promise<void> {
    const context = this.getUIContext().getHostContext() as common.UIAbilityContext;
    try {
      if (on) {
        await ApiServer.getInstance().start(context, this.activeModelId, 8080);
      } else {
        await ApiServer.getInstance().stop();
      }
      this.apiRunning = ApiServer.getInstance().getStatus().running;
    } catch (error) {
      this.apiRunning = ApiServer.getInstance().getStatus().running;
      this.error = (error as Error).message;
    }
  }

  private openVoiceModels(): void {
    let controller: CustomDialogController | null = null;
    controller = new CustomDialogController({
      builder: VoiceModelsSheet({}),
      autoCancel: true,
      alignment: DialogAlignment.Bottom,
      customStyle: true
    });
    controller.open();
  }

  private resetApiSettings(): void {
    const store = SettingsStore.getInstance();
    Promise.all([
      store.putBoolean(API_AUTH_ENABLED_KEY, true),
      store.putBoolean(API_BIND_ALL_KEY, false),
      store.putBoolean(API_CORS_ENABLED_KEY, false),
      store.putBoolean(API_HTTPS_URL_KEY, false),
      store.putString(API_CORS_ORIGINS_KEY, ''),
      store.putString(API_TOKEN_SETTING_KEY, '')
    ]).then(() => {
      this.settingsRevision++;
      this.status = tr('API 配置已重置');
    }).catch((error: Error) => {
      this.error = error.message;
    });
  }

  private saveDefaultProvider(provider: string): void {
    this.defaultProvider = provider;
    SettingsStore.getInstance().putString(APP_DEFAULT_PROVIDER_KEY, provider).catch((error: Error) => {
      this.error = error.message;
    });
  }

  private showUpdateDialog(message: string): void {
    AlertDialog.show({
      title: tr('检查更新'),
      message: message,
      primaryButton: {
        value: tr('打开应用市场'),
        action: () => this.openAppGallery()
      },
      secondaryButton: {
        value: tr('关闭'),
        action: () => {}
      }
    });
  }

  private showPrivacyPolicy(): void {
    let controller: CustomDialogController | null = null;
    controller = new CustomDialogController({
      builder: InfoSheet({
        title: tr('隐私政策'),
        message: privacyPolicyText(),
        onCopy: () => {
          try {
            const data = pasteboard.createData(pasteboard.MIMETYPE_TEXT_PLAIN, privacyPolicyText());
            pasteboard.getSystemPasteboard().setData(data).then(() => {
              promptAction.showToast({ message: tr('隐私政策已复制') });
            });
          } catch (error) {
            promptAction.showToast({ message: tr('复制失败') });
          }
        }
      }),
      autoCancel: true,
      alignment: DialogAlignment.Bottom,
      customStyle: true
    });
    controller.open();
  }

  private showAbout(): void {
    const version = this.appVersion ? `${tr('版本 ')}${this.appVersion}\n\n` : '';
    const engine = this.engineVersion;
    AlertDialog.show({
      title: tr('关于 MNN Chat'),
      message: `${version}${engine ? `${tr('MNN 引擎 ')}${engine}\n\n` : ''}${tr('基于 MNN 推理引擎的端侧大模型聊天客户端。\n\n')}` +
        tr('聊天记录、模型与配置仅保存在本机，推理过程完全离线。'),
      primaryButton: {
        value: tr('项目主页'),
        action: () => this.openWebPage('https://github.com/alibaba/MNN')
      },
      secondaryButton: {
        value: tr('关闭'),
        action: () => {}
      }
    });
  }

  private toggleAudioReply(value: boolean): void {
    this.audioReply = value;
    SettingsStore.getInstance().putBoolean(APP_AUDIO_REPLY_KEY, value).catch((error: Error) => {
      this.error = error.message;
    });
  }

  private toggleStopDownloadsOnChat(value: boolean): void {
    this.stopDownloadsOnChat = value;
    SettingsStore.getInstance().putBoolean(APP_STOP_DOWNLOAD_ON_CHAT_KEY, value).catch((error: Error) => {
      this.error = error.message;
    });
  }

  private toggleShowMetrics(value: boolean): void {
    this.showMetrics = value;
    SettingsStore.getInstance().putBoolean(APP_SHOW_METRICS_KEY, value).catch((error: Error) => {
      this.error = error.message;
    });
  }

  private refreshAppInfo(): void {
    try {
      const info = bundleManager.getBundleInfoForSelfSync(bundleManager.BundleFlag.GET_BUNDLE_INFO_DEFAULT);
      this.appVersion = info.versionName;
    } catch (error) {
      this.appVersion = '';
    }
    this.engineVersion = mnnVersion();
  }

  private refreshStorage(): void {
    const context = this.getUIContext().getHostContext() as common.UIAbilityContext;
    StorageService.getInstance().snapshot(context).then((snapshot: StorageSnapshot) => {
      this.storage = snapshot;
    }).catch((error: Error) => {
      this.error = error.message;
    });
  }

  private clearModelCache(entry: StorageEntry): void {
    const context = this.getUIContext().getHostContext() as common.UIAbilityContext;
    const freed = StorageService.getInstance().clearModelCache(context, entry);
    this.status = `${tr('已清理 ')}${entry.modelName}${tr(' 缓存 ')}${this.formatBytes(freed)}`;
    this.refreshStorage();
  }

  private clearOrphanCaches(): void {
    const context = this.getUIContext().getHostContext() as common.UIAbilityContext;
    const freed = StorageService.getInstance().clearOrphanCaches(context, this.storage);
    this.status = `${tr('已清理孤儿缓存 ')}${this.formatBytes(freed)}`;
    this.refreshStorage();
  }

  private clearCache(): void {
    const context = this.getUIContext().getHostContext() as common.UIAbilityContext;
    const freed = StorageService.getInstance().clearAllCaches(context);
    this.status = `${tr('缓存已清理 ')}${this.formatBytes(freed)}`;
    this.error = '';
    this.refreshStorage();
  }

  private formatBytes(bytes: number): string {
    if (bytes >= 1024 * 1024 * 1024) {
      return `${(bytes / 1024 / 1024 / 1024).toFixed(2)} GB`;
    }
    if (bytes >= 1024 * 1024) {
      return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
    }
    if (bytes >= 1024) {
      return `${(bytes / 1024).toFixed(1)} KB`;
    }
    return `${Math.max(0, bytes)} B`;
  }

  private onActiveModelChanged(): void {
    this.loadSettings();
  }

  private loadSettings(): void {
    const modelId = this.activeModelId;
    if (!modelId) {
      return;
    }
    const sequence = ++this.loadSequence;
    ModelRepository.getInstance().getModel(modelId).then(async (model) => {
      const modelName = model?.name || modelId;
      const capabilities = await ModelRepository.getInstance().getCapabilities(modelId);
      const settings = await SettingsStore.getInstance().getModelRuntimeSettings(modelId);
      if (sequence !== this.loadSequence || modelId !== this.activeModelId) {
        return;
      }
      this.modelName = modelName;
      this.isDiffusion = capabilities.diffusion;
      this.settingsWatchSuppressed = true;
      this.settings = settings;
      this.settingsWatchSuppressed = false;
      this.status = '';
      this.error = '';
    }).catch((error: Error) => {
      if (sequence === this.loadSequence) {
        this.error = error.message;
      }
    });
  }

  private copySettings(): ModelRuntimeSettings {
    const copy = new ModelRuntimeSettings();
    copy.backendType = this.settings.backendType;
    copy.threadNum = this.settings.threadNum;
    copy.precision = this.settings.precision;
    copy.memory = this.settings.memory;
    copy.useMmap = this.settings.useMmap;
    copy.promptCache = this.settings.promptCache;
    copy.maxTokens = this.settings.maxTokens;
    copy.systemPrompt = this.settings.systemPrompt;
    copy.thinking = this.settings.thinking;
    copy.samplerType = this.settings.samplerType;
    copy.temperature = this.settings.temperature;
    copy.topP = this.settings.topP;
    copy.topK = this.settings.topK;
    copy.minP = this.settings.minP;
    copy.tfsZ = this.settings.tfsZ;
    copy.typical = this.settings.typical;
    copy.penalty = this.settings.penalty;
    copy.presencePenalty = this.settings.presencePenalty;
    copy.frequencyPenalty = this.settings.frequencyPenalty;
    copy.penaltyWindow = this.settings.penaltyWindow;
    copy.nGram = this.settings.nGram;
    copy.nGramFactor = this.settings.nGramFactor;
    copy.diffusionSteps = this.settings.diffusionSteps;
    copy.imageWidth = this.settings.imageWidth;
    copy.imageHeight = this.settings.imageHeight;
    copy.diffusionSeed = this.settings.diffusionSeed;
    copy.diffusionMemoryMode = this.settings.diffusionMemoryMode;
    return copy;
  }

  private samplerIndex(): number {
    switch (this.settings.samplerType) {
      case RuntimeSamplerType.MIXED:
        return 0;
      case RuntimeSamplerType.GREEDY:
        return 1;
      case RuntimeSamplerType.PENALTY:
        return 2;
      case RuntimeSamplerType.TEMPERATURE:
        return 3;
      case RuntimeSamplerType.TOP_K:
        return 4;
      default:
        return 5;
    }
  }

  private save(): void {
    this.clearAutoSaveTimer();
    this.persistSettings(tr('设置已保存，将在下次生成前应用'));
  }

  /** Every edit auto-persists (debounced) so changes survive leaving the page. */
  private onSettingsEdited(): void {
    if (this.settingsWatchSuppressed) {
      return;
    }
    this.clearAutoSaveTimer();
    this.autoSaveTimerId = setTimeout(() => {
      this.autoSaveTimerId = -1;
      this.persistSettings(tr('设置已自动保存，将在下次生成前应用'));
    }, 600);
  }

  private clearAutoSaveTimer(): void {
    if (this.autoSaveTimerId >= 0) {
      clearTimeout(this.autoSaveTimerId);
      this.autoSaveTimerId = -1;
    }
  }

  aboutToDisappear(): void {
    if (this.autoSaveTimerId >= 0) {
      this.clearAutoSaveTimer();
      this.persistSettings(tr('设置已自动保存，将在下次生成前应用'));
    }
  }

  private persistSettings(message: string): void {
    if (!this.activeModelId) {
      return;
    }
    if (this.busy) {
      // A previous write is still in flight; retry shortly so the edit is not lost.
      this.autoSaveTimerId = setTimeout(() => {
        this.autoSaveTimerId = -1;
        this.persistSettings(message);
      }, 200);
      return;
    }
    this.busy = true;
    SettingsStore.getInstance().putModelRuntimeSettings(this.activeModelId, this.settings).then((revision: number) => {
      this.settingsRevision = revision;
      this.status = message;
      this.error = '';
    }).catch((error: Error) => {
      this.error = error.message;
    }).finally(() => {
      this.busy = false;
    });
  }

  private reset(): void {
    if (this.busy) {
      return;
    }
    this.busy = true;
    SettingsStore.getInstance().resetModelRuntimeSettings(this.activeModelId).then((revision: number) => {
      this.settingsRevision = revision;
      this.loadSettings();
      this.status = tr('已恢复默认设置');
    }).catch((error: Error) => {
      this.error = error.message;
    }).finally(() => {
      this.busy = false;
    });
  }

  private videoFrameIndex(value: number): number {
    const values: number[] = [2, 4, 6, 8];
    const index = values.indexOf(value);
    return index >= 0 ? index : 1;
  }

  private videoFrameAt(index: number): number {
    const values: number[] = [2, 4, 6, 8];
    return index >= 0 && index < values.length ? values[index] : 4;
  }

  private videoSizeIndex(value: number): number {
    const values: number[] = [256, 320, 384];
    const index = values.indexOf(value);
    return index >= 0 ? index : 1;
  }

  private videoSizeAt(index: number): number {
    const values: number[] = [256, 320, 384];
    return index >= 0 && index < values.length ? values[index] : 320;
  }

  private updateVideoFrames(value: number): void {
    this.videoFrames = value;
    SettingsStore.getInstance().putNumber(APP_VIDEO_FRAMES_KEY, value).catch((error: Error) => {
      this.error = error.message;
    });
  }

  private updateVideoFrameSize(value: number): void {
    this.videoFrameSize = value;
    SettingsStore.getInstance().putNumber(APP_VIDEO_FRAME_SIZE_KEY, value).catch((error: Error) => {
      this.error = error.message;
    });
  }

  private stepIndex(steps: number): number {
    const values: number[] = [1, 2, 4, 6, 8, 10, 12, 16, 20];
    const index = values.indexOf(steps);
    return index >= 0 ? index : 5;
  }

  private stepAt(index: number): number {
    const values: number[] = [1, 2, 4, 6, 8, 10, 12, 16, 20];
    return index >= 0 && index < values.length ? values[index] : 10;
  }

  private imageSizeIndex(size: number): number {
    const sizes: number[] = [256, 384, 512, 640, 768, 1024];
    const index = sizes.indexOf(size);
    return index >= 0 ? index : 2;
  }

  private imageSizeAt(index: number): number {
    const sizes: number[] = [256, 384, 512, 640, 768, 1024];
    return index >= 0 && index < sizes.length ? sizes[index] : 512;
  }

  private memoryModeLabel(mode: number): string {
    if (mode === 0) {
      return tr('省内存');
    }
    return mode === 1 ? tr('高性能') : tr('均衡');
  }

  private memoryModeIndex(mode: number): number {
    if (mode === 0) {
      return 0;
    }
    return mode === 1 ? 2 : 1;
  }

  // By-reference object param: by-value @Builder params never refresh on state change,
  // which froze the displayed numbers while sliders moved (AppGallery review finding).
  @Builder
  private settingTitle($$: SettingTitleParam) {
    Row() {
      Text($$.title)
        .fontSize(15)
        .fontWeight(FontWeight.Medium)
        .layoutWeight(1)
      Text($$.value)
        .fontSize(13)
        .fontColor($r('app.color.text_secondary'))
    }
    .width('100%')
  }

  build() {
    Column() {
      Row({ space: 10 }) {
        Button('←')
          .width(40)
          .height(40)
          .fontSize(18)
          .padding(0)
          .fontColor($r('app.color.text_primary'))
          .backgroundColor($r('app.color.surface_muted'))
          .onClick(() => this.onExit())
        Column({ space: 4 }) {
          Text(tr('设置'))
            .fontSize(24)
            .fontWeight(FontWeight.Bold)
            .width('100%')
          Text(`${tr('推理参数')} · ${this.modelName || this.activeModelId}`)
            .fontSize(13)
            .fontColor($r('app.color.text_secondary'))
            .width('100%')
            .maxLines(1)
            .textOverflow({ overflow: TextOverflow.Ellipsis })
        }
        .alignItems(HorizontalAlign.Start)
        .layoutWeight(1)
      }
      .width('100%')
      .padding({ left: 16, right: 20, top: 14, bottom: 12 })

      Scroll() {
        Column({ space: 16 }) {
          Column({ space: 8 }) {
            Row() {
              Text(tr('华为账号（实名核验）'))
                .fontSize(15)
                .fontColor($r('app.color.text_primary'))
              Blank()
              Text(this.accountLoggedIn ? tr('已登录') : tr('未登录'))
                .fontSize(13)
                .fontColor($r('app.color.text_secondary'))
            }
            .width('100%')
            Text(this.accountLoggedIn
              ? tr('已核验账号 ') + this.accountLabel + tr('；AI 生成内容前需保持登录')
              : tr('按监管要求，使用 AI 生成内容前需登录华为账号完成实名核验'))
              .fontSize(12)
              .fontColor($r('app.color.text_hint'))
              .width('100%')
            Button(this.accountLoggedIn ? tr('退出登录') : tr('登录华为账号'))
              .fontSize(14)
              .height(36)
              .onClick(() => {
                if (this.accountLoggedIn) {
                  this.doHuaweiLogout();
                } else {
                  this.doHuaweiLogin();
                }
              })
          }
          .width('100%')
          .padding(16)
          .borderRadius(12)
          .backgroundColor($r('app.color.surface'))
          if (this.isDiffusion) {
            Column({ space: 8 }) {
              Row() {
                Text(tr('生成步数'))
                  .fontSize(15)
                  .fontWeight(FontWeight.Medium)
                  .layoutWeight(1)
                Text(`${this.settings.diffusionSteps}${tr(' 步')}`)
                  .fontSize(13)
                  .fontColor($r('app.color.text_secondary'))
              }
              .width('100%')
              Select([
                { value: '1' },
                { value: '2' },
                { value: '4' },
                { value: '6' },
                { value: '8' },
                { value: '10' },
                { value: '12' },
                { value: '16' },
                { value: '20' }
              ])
                .selected(this.stepIndex(this.settings.diffusionSteps))
                .onSelect((index: number) => {
                  const next = this.copySettings();
                  next.diffusionSteps = this.stepAt(index);
                  this.settings = next;
                })
              Text(tr('步数越高越慢；512×512、10 步在 CPU 上约 4 分钟，4 步约 2 分钟'))
                .fontSize(11)
                .fontColor($r('app.color.text_tertiary'))
                .width('100%')
            }
            .width('100%')
            .padding(14)
            .backgroundColor($r('app.color.surface'))
            .borderRadius(12)

            Column({ space: 8 }) {
              Row() {
                Text(tr('输出宽度'))
                  .fontSize(15)
                  .fontWeight(FontWeight.Medium)
                  .layoutWeight(1)
                Text(`${this.settings.imageWidth}`)
                  .fontSize(13)
                  .fontColor($r('app.color.text_secondary'))
              }
              .width('100%')
              Select([
                { value: '256' },
                { value: '384' },
                { value: '512' },
                { value: '640' },
                { value: '768' },
                { value: '1024' }
              ])
                .selected(this.imageSizeIndex(this.settings.imageWidth))
                .onSelect((index: number) => {
                  const next = this.copySettings();
                  next.imageWidth = this.imageSizeAt(index);
                  this.settings = next;
                })
              Row() {
                Text(tr('输出高度'))
                  .fontSize(15)
                  .fontWeight(FontWeight.Medium)
                  .layoutWeight(1)
                Text(`${this.settings.imageHeight}`)
                  .fontSize(13)
                  .fontColor($r('app.color.text_secondary'))
              }
              .width('100%')
              Select([
                { value: '256' },
                { value: '384' },
                { value: '512' },
                { value: '640' },
                { value: '768' },
                { value: '1024' }
              ])
                .selected(this.imageSizeIndex(this.settings.imageHeight))
                .onSelect((index: number) => {
                  const next = this.copySettings();
                  next.imageHeight = this.imageSizeAt(index);
                  this.settings = next;
                })
            }
            .width('100%')
            .padding(14)
            .backgroundColor($r('app.color.surface'))
            .borderRadius(12)

            Column({ space: 8 }) {
              Row() {
                Text(tr('随机种子'))
                  .fontSize(15)
                  .fontWeight(FontWeight.Medium)
                  .layoutWeight(1)
                Text(this.settings.diffusionSeed < 0 ? tr('随机') : `${this.settings.diffusionSeed}`)
                  .fontSize(13)
                  .fontColor($r('app.color.text_secondary'))
              }
              .width('100%')
              TextInput({ text: `${this.settings.diffusionSeed}`, placeholder: tr('42，-1 表示每次随机') })
                .type(InputType.Normal)
                .onChange((value: string) => {
                  if (value !== '' && value !== '-' && !/^-?\d+$/.test(value)) {
                    return;
                  }
                  const parsed = Number(value);
                  if (value === '' || value === '-' || Number.isNaN(parsed)) {
                    return;
                  }
                  const next = this.copySettings();
                  next.diffusionSeed = Math.trunc(parsed);
                  this.settings = next;
                })
            }
            .width('100%')
            .padding(14)
            .backgroundColor($r('app.color.surface'))
            .borderRadius(12)

            Column({ space: 8 }) {
              Row() {
                Text(tr('内存模式'))
                  .fontSize(15)
                  .fontWeight(FontWeight.Medium)
                  .layoutWeight(1)
                Text(this.memoryModeLabel(this.settings.diffusionMemoryMode))
                  .fontSize(13)
                  .fontColor($r('app.color.text_secondary'))
              }
              .width('100%')
              Select([
                { value: tr('省内存') },
                { value: tr('均衡') },
                { value: tr('高性能') }
              ])
                .selected(this.memoryModeIndex(this.settings.diffusionMemoryMode))
                .onSelect((index: number) => {
                  const next = this.copySettings();
                  next.diffusionMemoryMode = index === 0 ? 0 : (index === 1 ? 2 : 1);
                  this.settings = next;
                })
            }
            .width('100%')
            .padding(14)
            .backgroundColor($r('app.color.surface'))
            .borderRadius(12)
          }

          if (!this.isDiffusion) {
          Column({ space: 8 }) {
            this.settingTitle({ title: tr('后端'), value: runtimeBackendLabel(this.settings.backendType) })
            Select([
              { value: 'CPU' },
              { value: 'OpenCL' },
              { value: 'CANN (NPU)' }
            ])
              .selected(this.settings.backendType === RuntimeBackendType.CANN ? 2 :
                (this.settings.backendType === RuntimeBackendType.OPENCL ? 1 : 0))
              .onSelect((index: number) => {
                const next = this.copySettings();
                next.backendType = index === 2 ? RuntimeBackendType.CANN :
                  (index === 1 ? RuntimeBackendType.OPENCL : RuntimeBackendType.CPU);
                this.settings = next;
              })
          }
          .width('100%')
          .padding(14)
          .backgroundColor($r('app.color.surface'))
          .borderRadius(12)

          Column({ space: 8 }) {
            this.settingTitle({ title: tr('线程数'), value: this.settings.threadNum.toString() })
            Slider({ value: this.settings.threadNum, min: 1, max: 16, step: 1 })
              .onChange((value: number) => {
                const next = this.copySettings();
                next.threadNum = Math.round(value);
                this.settings = next;
              })
          }
          .width('100%')
          .padding(14)
          .backgroundColor($r('app.color.surface'))
          .borderRadius(12)

          Column({ space: 8 }) {
            this.settingTitle({ title: tr('精度'), value: this.settings.precision })
            Select([
              { value: tr('低精度') },
              { value: tr('标准精度') },
              { value: tr('高精度') }
            ])
              .selected(this.settings.precision === RuntimePrecision.LOW ? 0 :
                (this.settings.precision === RuntimePrecision.NORMAL ? 1 : 2))
              .onSelect((index: number) => {
                const next = this.copySettings();
                next.precision = index === 0 ? RuntimePrecision.LOW :
                  (index === 1 ? RuntimePrecision.NORMAL : RuntimePrecision.HIGH);
                this.settings = next;
              })
          }
          .width('100%')
          .padding(14)
          .backgroundColor($r('app.color.surface'))
          .borderRadius(12)

          Column({ space: 8 }) {
            this.settingTitle({ title: tr('内存模式'), value: this.settings.memory })
            Select([
              { value: tr('低内存') },
              { value: tr('标准') },
              { value: tr('高性能') }
            ])
              .selected(this.settings.memory === RuntimeMemory.LOW ? 0 :
                (this.settings.memory === RuntimeMemory.NORMAL ? 1 : 2))
              .onSelect((index: number) => {
                const next = this.copySettings();
                next.memory = index === 0 ? RuntimeMemory.LOW :
                  (index === 1 ? RuntimeMemory.NORMAL : RuntimeMemory.HIGH);
                this.settings = next;
              })
          }
          .width('100%')
          .padding(14)
          .backgroundColor($r('app.color.surface'))
          .borderRadius(12)

          Row() {
            Text(tr('内存映射'))
              .fontSize(15)
              .layoutWeight(1)
            Toggle({ type: ToggleType.Switch, isOn: this.settings.useMmap })
              .onChange((value: boolean) => {
                const next = this.copySettings();
                next.useMmap = value;
                this.settings = next;
              })
          }
          .width('100%')
          .padding(14)
          .backgroundColor($r('app.color.surface'))
          .borderRadius(12)

          Row() {
            Text('Prompt Cache')
              .fontSize(15)
              .layoutWeight(1)
            Toggle({ type: ToggleType.Switch, isOn: this.settings.promptCache })
              .onChange((value: boolean) => {
                const next = this.copySettings();
                next.promptCache = value;
                this.settings = next;
              })
          }
          .width('100%')
          .padding(14)
          .backgroundColor($r('app.color.surface'))
          .borderRadius(12)

          Row() {
            Text(tr('思考模式'))
              .fontSize(15)
              .layoutWeight(1)
            Toggle({ type: ToggleType.Switch, isOn: this.settings.thinking })
              .onChange((value: boolean) => {
                const next = this.copySettings();
                next.thinking = value;
                this.settings = next;
              })
          }
          .width('100%')
          .padding(14)
          .backgroundColor($r('app.color.surface'))
          .borderRadius(12)

          Column({ space: 8 }) {
            this.settingTitle({ title: tr('最大生成 Token'), value: this.settings.maxTokens.toString() })
            Slider({ value: this.settings.maxTokens, min: 64, max: 2048, step: 64 })
              .onChange((value: number) => {
                const next = this.copySettings();
                next.maxTokens = Math.round(value);
                this.settings = next;
              })
          }
          .width('100%')
          .padding(14)
          .backgroundColor($r('app.color.surface'))
          .borderRadius(12)

          Column({ space: 8 }) {
            this.settingTitle({ title: tr('采样器'), value: this.settings.samplerType })
            Select([
              { value: tr('混合采样') },
              { value: tr('贪心') },
              { value: tr('惩罚采样') },
              { value: tr('温度') },
              { value: 'Top-K' },
              { value: 'Top-P' }
            ])
              .selected(this.samplerIndex())
              .onSelect((index: number) => {
                const next = this.copySettings();
                const values: RuntimeSamplerType[] = [
                  RuntimeSamplerType.MIXED,
                  RuntimeSamplerType.GREEDY,
                  RuntimeSamplerType.PENALTY,
                  RuntimeSamplerType.TEMPERATURE,
                  RuntimeSamplerType.TOP_K,
                  RuntimeSamplerType.TOP_P
                ];
                next.samplerType = values[index];
                this.settings = next;
              })
          }
          .width('100%')
          .padding(14)
          .backgroundColor($r('app.color.surface'))
          .borderRadius(12)

          Column({ space: 8 }) {
            this.settingTitle({ title: 'Temperature', value: this.settings.temperature.toFixed(2) })
            Slider({ value: this.settings.temperature, min: 0.05, max: 2, step: 0.05 })
              .enabled(this.settings.samplerType !== RuntimeSamplerType.GREEDY &&
                this.settings.samplerType !== RuntimeSamplerType.TOP_K &&
                this.settings.samplerType !== RuntimeSamplerType.PENALTY)
              .onChange((value: number) => {
                const next = this.copySettings();
                next.temperature = value;
                this.settings = next;
              })
            this.settingTitle({ title: 'Top-P', value: this.settings.topP.toFixed(2) })
            Slider({ value: this.settings.topP, min: 0, max: 1, step: 0.05 })
              .enabled(this.settings.samplerType === RuntimeSamplerType.MIXED ||
                this.settings.samplerType === RuntimeSamplerType.TOP_P)
              .onChange((value: number) => {
                const next = this.copySettings();
                next.topP = value;
                this.settings = next;
              })
            this.settingTitle({ title: 'Top-K', value: this.settings.topK.toString() })
            Slider({ value: this.settings.topK, min: 1, max: 200, step: 1 })
              .enabled(this.settings.samplerType === RuntimeSamplerType.MIXED ||
                this.settings.samplerType === RuntimeSamplerType.TOP_K)
              .onChange((value: number) => {
                const next = this.copySettings();
                next.topK = Math.round(value);
                this.settings = next;
              })
            this.settingTitle({ title: 'Min-P', value: this.settings.minP.toFixed(2) })
            Slider({ value: this.settings.minP, min: 0, max: 1, step: 0.01 })
              .enabled(this.settings.samplerType === RuntimeSamplerType.MIXED)
              .onChange((value: number) => {
                const next = this.copySettings();
                next.minP = value;
                this.settings = next;
              })
            this.settingTitle({ title: 'TFS-Z', value: this.settings.tfsZ.toFixed(2) })
            Slider({ value: this.settings.tfsZ, min: 0, max: 1, step: 0.01 })
              .enabled(this.settings.samplerType === RuntimeSamplerType.MIXED)
              .onChange((value: number) => {
                const next = this.copySettings();
                next.tfsZ = value;
                this.settings = next;
              })
            this.settingTitle({ title: 'Typical', value: this.settings.typical.toFixed(2) })
            Slider({ value: this.settings.typical, min: 0, max: 1, step: 0.01 })
              .enabled(this.settings.samplerType === RuntimeSamplerType.MIXED)
              .onChange((value: number) => {
                const next = this.copySettings();
                next.typical = value;
                this.settings = next;
              })
            this.settingTitle({ title: tr('重复惩罚'), value: this.settings.penalty.toFixed(2) })
            Slider({ value: this.settings.penalty, min: 1, max: 2, step: 0.01 })
              .enabled(this.settings.samplerType === RuntimeSamplerType.PENALTY)
              .onChange((value: number) => {
                const next = this.copySettings();
                next.penalty = value;
                this.settings = next;
              })
            this.settingTitle({ title: 'N-Gram', value: this.settings.nGram.toString() })
            Slider({ value: this.settings.nGram, min: 0, max: 16, step: 1 })
              .enabled(this.settings.samplerType === RuntimeSamplerType.PENALTY)
              .onChange((value: number) => {
                const next = this.copySettings();
                next.nGram = Math.round(value);
                this.settings = next;
              })
            this.settingTitle({ title: 'N-Gram Factor', value: this.settings.nGramFactor.toFixed(2) })
            Slider({ value: this.settings.nGramFactor, min: 0, max: 2, step: 0.01 })
              .enabled(this.settings.samplerType === RuntimeSamplerType.PENALTY)
              .onChange((value: number) => {
                const next = this.copySettings();
                next.nGramFactor = value;
                this.settings = next;
              })
          }
          .width('100%')
          .padding(14)
          .backgroundColor($r('app.color.surface'))
          .borderRadius(12)

          Column({ space: 8 }) {
            Text(tr('系统提示词'))
              .fontSize(15)
              .fontWeight(FontWeight.Medium)
              .width('100%')
            TextArea({ text: this.settings.systemPrompt })
              .height(110)
              .onChange((value: string) => {
                const next = this.copySettings();
                next.systemPrompt = value;
                this.settings = next;
              })
          }
          .width('100%')
          .padding(14)
          .backgroundColor($r('app.color.surface'))
          .borderRadius(12)
          }

          Column({ space: 8 }) {
            Text(tr('模型市场令牌'))
              .fontSize(17)
              .fontWeight(FontWeight.Bold)
              .fontColor($r('app.color.text_primary'))
              .width('100%')
            Text(tr('公开模型无需令牌；私有仓库需填写平台 access token，仅保存在本机。'))
              .fontSize(11)
              .lineHeight(17)
              .fontColor($r('app.color.text_tertiary'))
              .width('100%')
            TextInput({ text: this.tokens.modelScope, placeholder: 'ModelScope access token' })
              .type(InputType.Password)
              .onChange((value: string) => {
                const next = this.copyTokens();
                next.modelScope = value;
                this.tokens = next;
              })
            TextInput({ text: this.tokens.modelers, placeholder: 'Modelers access token' })
              .type(InputType.Password)
              .onChange((value: string) => {
                const next = this.copyTokens();
                next.modelers = value;
                this.tokens = next;
              })
            Button(tr('保存令牌'))
              .height(34)
              .fontSize(13)
              .backgroundColor($r('app.color.brand_tint'))
              .fontColor($r('app.color.brand'))
              .onClick(() => this.saveTokens())
          }
          .width('100%')
          .padding(14)
          .backgroundColor($r('app.color.surface'))
          .borderRadius(12)

          Column({ space: 10 }) {
            Text(tr('应用设置'))
              .fontSize(17)
              .fontWeight(FontWeight.Bold)
              .fontColor($r('app.color.text_primary'))
              .width('100%')
            Row() {
              Text(tr('显示性能指标'))
                .fontSize(15)
                .layoutWeight(1)
              Toggle({ type: ToggleType.Switch, isOn: this.showMetrics })
                .onChange((value: boolean) => this.toggleShowMetrics(value))
            }
            .width('100%')
            Row() {
              Text(tr('聊天时暂停下载'))
                .fontSize(15)
                .layoutWeight(1)
              Toggle({ type: ToggleType.Switch, isOn: this.stopDownloadsOnChat })
                .onChange((value: boolean) => this.toggleStopDownloadsOnChat(value))
            }
            .width('100%')
            Row({ space: 8 }) {
              Text(tr('默认下载源'))
                .fontSize(15)
                .layoutWeight(1)
              ForEach([PROVIDER_MODEL_SCOPE, PROVIDER_MODELERS], (provider: string) => {
                Button(provider)
                  .height(30)
                  .fontSize(11)
                  .fontColor(this.defaultProvider === provider ? Color.White : $r('app.color.text_secondary'))
                  .backgroundColor(this.defaultProvider === provider ? $r('app.color.brand') : $r('app.color.surface_muted'))
                  .onClick(() => this.saveDefaultProvider(provider))
              }, (provider: string) => provider)
            }
            .width('100%')
            Row() {
              Text(tr('模型回复语音（需模型支持）'))
                .fontSize(15)
                .layoutWeight(1)
              Toggle({ type: ToggleType.Switch, isOn: this.audioReply })
                .onChange((value: boolean) => this.toggleAudioReply(value))
            }
            .width('100%')
            Text(tr('仅对带 talker 的 Omni 模型生效；体积较大的模型合成语音时可能超出系统内存限制'))
              .fontSize(11)
              .lineHeight(17)
              .fontColor($r('app.color.text_tertiary'))
              .width('100%')
            Row() {
              Text(tr('视频采样帧数'))
                .fontSize(15)
                .layoutWeight(1)
              Select([
                { value: '2' },
                { value: '4' },
                { value: '6' },
                { value: '8' }
              ])
                .selected(this.videoFrameIndex(this.videoFrames))
                .onSelect((index: number) => this.updateVideoFrames(this.videoFrameAt(index)))
            }
            .width('100%')
            Row() {
              Text(tr('视频帧尺寸'))
                .fontSize(15)
                .layoutWeight(1)
              Select([
                { value: '256' },
                { value: '320' },
                { value: '384' }
              ])
                .selected(this.videoSizeIndex(this.videoFrameSize))
                .onSelect((index: number) => this.updateVideoFrameSize(this.videoSizeAt(index)))
            }
            .width('100%')
            Text(tr('帧数和尺寸越大理解越准，但视频首字延迟越高；默认 4 帧 / 320px'))
              .fontSize(11)
              .lineHeight(17)
              .fontColor($r('app.color.text_tertiary'))
              .width('100%')
            Text(tr('API'))
              .fontSize(15)
              .fontWeight(FontWeight.Medium)
              .fontColor($r('app.color.text_primary'))
              .width('100%')
            Row({ space: 8 }) {
              Column({ space: 2 }) {
                Text(tr('本地 API 服务'))
                  .fontSize(13)
                  .fontColor($r('app.color.text_body'))
                  .width('100%')
                Text(tr('提供本地对话接口；在控制台启动服务、查看地址与请求日志'))
                  .fontSize(11)
                  .lineHeight(17)
                  .fontColor($r('app.color.text_tertiary'))
                  .width('100%')
              }
              .alignItems(HorizontalAlign.Start)
              .layoutWeight(1)
              Button(tr('打开控制台'))
                .height(32)
                .fontSize(12)
                .onClick(() => this.onOpenApi())
            }
            .width('100%')
            Row() {
              Text(tr('启用本地 API 服务'))
                .fontSize(13)
                .fontColor($r('app.color.text_body'))
                .layoutWeight(1)
              Toggle({ type: ToggleType.Switch, isOn: this.apiRunning })
                .onChange((value: boolean) => this.toggleApiService(value))
            }
            .width('100%')
            Row() {
              Button(tr('重置 API 配置'))
                .height(32)
                .fontSize(12)
                .backgroundColor($r('app.color.surface_muted'))
                .fontColor($r('app.color.text_muted'))
                .onClick(() => this.resetApiSettings())
            }
            .width('100%')
            Row() {
              Text(tr('语音模型管理'))
                .fontSize(13)
                .fontColor($r('app.color.text_body'))
                .layoutWeight(1)
              Button(tr('打开'))
                .height(32)
                .fontSize(12)
                .onClick(() => this.openVoiceModels())
            }
            .width('100%')
            Text(tr('存储管理'))
              .fontSize(15)
              .fontWeight(FontWeight.Medium)
              .fontColor($r('app.color.text_primary'))
              .width('100%')
            Text(`${tr('设备存储 已用 ')}${this.formatBytes(this.storage.totalBytes - this.storage.freeBytes)} / ` +
              `${this.formatBytes(this.storage.totalBytes)}${tr(' · 可用 ')}${this.formatBytes(this.storage.freeBytes)}`)
              .fontSize(12)
              .fontColor($r('app.color.text_secondary'))
              .width('100%')
            Text(`${tr('模型文件 ')}${this.formatBytes(this.storage.modelBytes)}${tr(' · 运行缓存 ')}` +
              `${this.formatBytes(this.storage.cacheBytes)}${tr(' · 下载临时 ')}${this.formatBytes(this.storage.downloadBytes)}` +
              (this.storage.orphanBytes > 0 ? `${tr(' · 孤儿缓存 ')}${this.formatBytes(this.storage.orphanBytes)}` : ''))
              .fontSize(11)
              .lineHeight(17)
              .fontColor($r('app.color.text_tertiary'))
              .width('100%')
            ForEach(this.storage.entries, (entry: StorageEntry) => {
              if (entry.modelBytes > 0 || entry.cacheBytes > 0) {
                Row({ space: 8 }) {
                  Column({ space: 2 }) {
                    Text(entry.orphan ? `${entry.modelName}${tr('（已删除模型）')}` : entry.modelName)
                      .fontSize(13)
                      .fontColor($r('app.color.text_body'))
                      .maxLines(1)
                      .textOverflow({ overflow: TextOverflow.Ellipsis })
                      .width('100%')
                    Text(entry.orphan ? `${tr('孤儿缓存 ')}${this.formatBytes(entry.cacheBytes)}` :
                      `${tr('模型 ')}${this.formatBytes(entry.modelBytes)}${tr(' · 缓存 ')}${this.formatBytes(entry.cacheBytes)}`)
                      .fontSize(11)
                      .fontColor($r('app.color.text_tertiary'))
                      .width('100%')
                  }
                  .layoutWeight(1)
                  .alignItems(HorizontalAlign.Start)
                  if (entry.cacheBytes > 0) {
                    Button(tr('清理'))
                      .height(30)
                      .fontSize(12)
                      .backgroundColor($r('app.color.brand_tint'))
                      .fontColor($r('app.color.brand'))
                      .onClick(() => this.clearModelCache(entry))
                  }
                }
                .width('100%')
              }
            }, (entry: StorageEntry) => entry.modelId)
            Row({ space: 10 }) {
              if (this.storage.orphanBytes > 0) {
                Button(tr('清理孤儿缓存'))
                  .layoutWeight(1)
                  .height(34)
                  .fontSize(13)
                  .backgroundColor($r('app.color.surface_muted'))
                  .fontColor($r('app.color.text_muted'))
                  .onClick(() => this.clearOrphanCaches())
              }
              Button(tr('清理全部缓存'))
                .layoutWeight(1)
                .height(34)
                .fontSize(13)
                .backgroundColor($r('app.color.surface_muted'))
                .fontColor($r('app.color.text_muted'))
                .onClick(() => this.clearCache())
            }
            .width('100%')
            Text(this.appVersion ? `${tr('版本 ')}${this.appVersion}` : tr('版本未知'))
              .fontSize(14)
              .fontColor($r('app.color.text_body'))
              .width('100%')
            Text(this.engineVersion ? `${tr('MNN 引擎 ')}${this.engineVersion}` : tr('MNN 引擎版本未知'))
              .fontSize(13)
              .fontColor($r('app.color.text_secondary'))
              .width('100%')
            Row({ space: 10 }) {
              Button(tr('检查更新'))
                .layoutWeight(1)
                .height(34)
                .fontSize(13)
                .backgroundColor($r('app.color.brand_tint'))
                .fontColor($r('app.color.brand'))
                .onClick(() => this.checkForUpdate())
              Button(tr('关于'))
                .layoutWeight(1)
                .height(34)
                .fontSize(13)
                .backgroundColor($r('app.color.surface_muted'))
                .fontColor($r('app.color.text_muted'))
                .onClick(() => this.showAbout())
              Button(tr('调试测试'))
                .layoutWeight(1)
                .height(34)
                .fontSize(13)
                .backgroundColor($r('app.color.surface_muted'))
                .fontColor($r('app.color.text_muted'))
                .onClick(() => this.onOpenDebug())
            }
            .width('100%')
            Text(tr('隐私政策'))
              .fontSize(13)
              .fontColor($r('app.color.brand'))
              .onClick(() => this.showPrivacyPolicy())
            Text(tr('聊天记录、模型与配置仅保存在本机；API 服务只在启动后监听本机或局域网。'))
              .fontSize(12)
              .lineHeight(19)
              .fontColor($r('app.color.text_secondary'))
              .width('100%')
          }
          .width('100%')
          .padding(14)
          .backgroundColor($r('app.color.surface'))
          .borderRadius(12)

          Row({ space: 10 }) {
            Button(tr('恢复默认'))
              .layoutWeight(1)
              .enabled(!this.busy)
              .onClick(() => this.reset())
            Button(tr('保存设置'))
              .layoutWeight(1)
              .enabled(!this.busy)
              .fontColor(Color.White)
              .backgroundColor($r('app.color.brand'))
              .onClick(() => this.save())
          }

          if (this.status) {
            Text(this.status)
              .fontSize(13)
              .fontColor($r('app.color.success'))
              .width('100%')
          }
          if (this.error) {
            Text(`${tr('错误：')}${this.error}`)
              .fontSize(13)
              .fontColor($r('app.color.danger'))
              .width('100%')
          }
        }
        .padding({ left: 16, right: 16, bottom: 20 })
      }
      .layoutWeight(1)
    }
    .width('100%')
    .height('100%')
    .backgroundColor($r('app.color.background'))
  }
}
