// Real-identity gate for AI-generated content (AppGallery review requirement).
// Uses Huawei Account Kit authorization (openid/unionID) as the real-name proof;
// Huawei accounts are real-name verified, satisfying the "Huawei account" option.
// The identity is stored locally only; no server is involved.
import { authentication } from '@kit.AccountKit';
import { common } from '@kit.AbilityKit';
import { util } from '@kit.ArkTS';
import { SettingsStore } from './SettingsStore';

const ACCOUNT_KEY = 'hw_account_identity';

export class HuaweiAccount {
  unionID: string = '';
  openID: string = '';
  loginTime: number = 0;
}

export class AuthService {
  private static account: HuaweiAccount | undefined = undefined;
  private static loaded = false;

  static async load(): Promise<HuaweiAccount | undefined> {
    if (AuthService.loaded) {
      return AuthService.account;
    }
    let json = '';
    try {
      json = await SettingsStore.getInstance().getString(ACCOUNT_KEY, '');
    } catch (e) {
      // SettingsStore may not be initialized yet on first launch; stay unloaded so a
      // later call retries instead of caching a false "signed out" state.
      return undefined;
    }
    if (json) {
      try {
        const acc = JSON.parse(json) as HuaweiAccount;
        if (acc.unionID || acc.openID) {
          AuthService.account = acc;
        }
      } catch (e) {
        AuthService.account = undefined;
      }
    }
    AuthService.loaded = true;
    return AuthService.account;
  }

  static isLoggedIn(): boolean {
    return AuthService.account !== undefined;
  }

  static current(): HuaweiAccount | undefined {
    return AuthService.account;
  }

  /** Runs Huawei Account authorization; resolves with the verified identity. */
  static async login(context: common.UIAbilityContext): Promise<HuaweiAccount> {
    const provider = new authentication.HuaweiIDProvider();
    const request = provider.createAuthorizationWithHuaweiIDRequest();
    // openid only: real-identity proof needs just the account identifier; the
    // profile scope would force the user to set a Huawei avatar/nickname first.
    request.scopes = ['openid'];
    request.forceAuthorization = true;
    request.state = util.generateRandomUUID();
    const controller = new authentication.AuthenticationController(context);
    const response = await controller.executeRequest(request) as authentication.AuthorizationWithHuaweiIDResponse;
    const unionID = response.data?.unionID ?? '';
    const openID = response.data?.openID ?? '';
    if (!unionID && !openID) {
      throw new Error('Huawei account returned empty identity');
    }
    const acc = new HuaweiAccount();
    acc.unionID = unionID;
    acc.openID = openID;
    acc.loginTime = Date.now();
    AuthService.account = acc;
    AuthService.loaded = true;
    await SettingsStore.getInstance().putString(ACCOUNT_KEY, JSON.stringify(acc));
    return acc;
  }

  static async logout(): Promise<void> {
    AuthService.account = undefined;
    AuthService.loaded = true;
    await SettingsStore.getInstance().putString(ACCOUNT_KEY, '');
  }
}