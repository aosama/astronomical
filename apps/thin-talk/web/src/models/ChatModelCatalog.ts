import type { ChatModel } from "./ChatModel";
import type { ChatPreferencesStore } from "../chat/ChatPreferencesStore";
import type { DaemonClient } from "../daemon/DaemonClient";
import type { ImageModel } from "./ImageModel";
import type { ImageModelDirectory } from "./ImageModelDirectory";
import type { ImageModelSelection } from "./ImageModelSelection";
import { sharedLibraryCatalogRead } from "../daemon/LibraryCatalogRead";
import type { ModelDescription } from "./ModelDescription";
import { ModelDescriptionDirectory } from "./ModelDescriptionDirectory";

/**
 * Owns the installed chat models, image models, model descriptions, and active
 * selections so ChatController stays focused on conversation and stream state.
 */
export class ChatModelCatalog {
  private readonly client: DaemonClient;
  private readonly preferencesStore: ChatPreferencesStore;
  private readonly imageModelDirectory: ImageModelDirectory;
  private readonly imageModelSelection: ImageModelSelection;
  private readonly modelDescriptionDirectory: ModelDescriptionDirectory;
  private readonly onChange: () => void;
  private installedChatModels: ChatModel[] = [];
  private activeChatModelID: string | null = null;

  public constructor(init: {
    client: DaemonClient;
    preferencesStore: ChatPreferencesStore;
    imageModelDirectory: ImageModelDirectory;
    imageModelSelection: ImageModelSelection;
    onChange: () => void;
  }) {
    this.client = init.client;
    this.preferencesStore = init.preferencesStore;
    this.imageModelDirectory = init.imageModelDirectory;
    this.imageModelSelection = init.imageModelSelection;
    this.onChange = init.onChange;
    this.modelDescriptionDirectory = new ModelDescriptionDirectory(init.client, init.onChange);
    this.imageModelSelection.onChange(init.onChange);
  }

  public get models(): readonly ChatModel[] {
    return this.installedChatModels;
  }

  public get selectedModelID(): string | null {
    return this.activeChatModelID;
  }

  public selectedModel(): ChatModel | undefined {
    return this.installedChatModels.find((model) => model.id === this.activeChatModelID);
  }

  public get imageModels(): readonly ImageModel[] {
    return this.imageModelSelection.installed;
  }

  public selectedImageModelID(): string | null {
    const selectedImageModel = this.imageModelSelection.current();
    return selectedImageModel != null ? selectedImageModel.id : null;
  }

  public get descriptions(): ReadonlyMap<string, ModelDescription> {
    return this.modelDescriptionDirectory.descriptions;
  }

  public preferImageModel(imageModelID: string | null): void {
    this.imageModelSelection.prefer(imageModelID);
  }

  /** Fetches the initial chat model catalog after handshake. */
  public async loadInitialChatModels(): Promise<readonly ChatModel[]> {
    this.installedChatModels = await this.client.fetchModels();
    this.activeChatModelID = this.pickInitialModelID();
    return this.installedChatModels;
  }

  /** Re-reads chat models while ready/empty, keeping the current choice if still installed. */
  public async relistChatModels(): Promise<boolean> {
    try {
      this.installedChatModels = await this.client.fetchModels();
    } catch {
      return false;
    }
    const currentID = this.activeChatModelID;
    if (currentID === null || !this.installedChatModels.some((model) => model.id === currentID)) {
      this.activeChatModelID = this.pickInitialModelID();
    }
    return true;
  }

  public refreshDescriptions(): void {
    void this.modelDescriptionDirectory.refresh();
  }

  /** Lists installed image models and descriptions using one shared catalog read. */
  public async refreshImageModels(): Promise<void> {
    const catalogRead = sharedLibraryCatalogRead(this.client);
    void this.modelDescriptionDirectory.refresh(catalogRead);
    try {
      this.imageModelSelection.updateInstalled(await this.imageModelDirectory.load(undefined, catalogRead));
    } catch {
      // Keep the previous list; the panel is a convenience, not a requirement.
    }
  }

  /** Switches the chat model future turns use. Unknown or unchanged IDs are ignored. */
  public selectModel(modelID: string): boolean {
    if (modelID === this.activeChatModelID || !this.installedChatModels.some((model) => model.id === modelID)) {
      return false;
    }
    this.activeChatModelID = modelID;
    this.preferencesStore.setModelID(modelID);
    this.onChange();
    return true;
  }

  /** Switches the image model future picture calls use. Unknown or unchanged IDs are ignored. */
  public selectImageModel(imageModelID: string): void {
    if (imageModelID === this.selectedImageModelID()) {
      return;
    }
    if (!this.imageModelSelection.installed.some((imageModel) => imageModel.id === imageModelID)) {
      return;
    }
    this.preferencesStore.setImageModelID(imageModelID);
    this.imageModelSelection.prefer(imageModelID);
  }

  private pickInitialModelID(): string | null {
    const preferredModelID = this.preferencesStore.current.modelID;
    if (preferredModelID != null && this.installedChatModels.some((model) => model.id === preferredModelID)) {
      return preferredModelID;
    }
    const firstModel = this.installedChatModels[0];
    return firstModel != null ? firstModel.id : null;
  }
}
