import { tr } from './I18n';
import { common } from '@kit.AbilityKit';
import { util } from '@kit.ArkTS';
import { fileIo, fileUri } from '@kit.CoreFileKit';
import { image } from '@kit.ImageKit';
import { photoAccessHelper } from '@kit.MediaLibraryKit';
import { systemShare } from '@kit.ShareKit';
import { uniformTypeDescriptor } from '@kit.ArkData';

/**
 * Save and share actions for chat images, mirroring the Android client's image menu.
 * Saving goes through the system "save to gallery" confirmation, so no media permission is needed.
 * AI-generated images carry an explicit "AI 生成" watermark in the exported file itself.
 */
export class ImageActions {
  static async saveToGallery(context: common.UIAbilityContext, path: string,
    aiGenerated: boolean = false): Promise<void> {
    const sourcePath = aiGenerated ? await ImageActions.watermarkedCopy(context, path) : path;
    const extension = aiGenerated ? 'png' : ImageActions.extensionOf(path);
    const uri = fileUri.getUriFromPath(sourcePath);
    const config: photoAccessHelper.PhotoCreationConfig = {
      title: `MNN_Chat_${Date.now()}`,
      fileNameExtension: extension,
      photoType: photoAccessHelper.PhotoType.IMAGE
    };
    const helper = photoAccessHelper.getPhotoAccessHelper(context);
    const targets = await helper.showAssetsCreationDialog([uri], [config]);
    if (targets.length === 0) {
      throw new Error(tr('未选择保存位置'));
    }
    ImageActions.copyFile(sourcePath, targets[0]);
  }

  static async share(context: common.UIAbilityContext, path: string,
    aiGenerated: boolean = false): Promise<void> {
    const sourcePath = aiGenerated ? await ImageActions.watermarkedCopy(context, path) : path;
    const extension = aiGenerated ? 'png' : ImageActions.extensionOf(path);
    const record: systemShare.SharedRecord = {
      utd: extension === 'png' ? uniformTypeDescriptor.UniformDataType.PNG :
        (extension === 'jpg' ? uniformTypeDescriptor.UniformDataType.JPEG :
          uniformTypeDescriptor.UniformDataType.IMAGE),
      uri: fileUri.getUriFromPath(sourcePath),
      title: path.substring(path.lastIndexOf('/') + 1)
    };
    const controller = new systemShare.ShareController(new systemShare.SharedData(record));
    await controller.show(context, {
      selectionMode: systemShare.SelectionMode.SINGLE,
      previewMode: systemShare.SharePreviewMode.DETAIL
    });
  }

  /** Renders the source image plus a visible "AI 生成" badge into a cached PNG copy. */
  private static async watermarkedCopy(context: common.UIAbilityContext, path: string): Promise<string> {
    const source = image.createImageSource(path);
    const info = await source.getImageInfo();
    const pixelMap = await source.createPixelMap();
    const width = info.size.width;
    const height = info.size.height;
    const canvas = new OffscreenCanvas(width, height);
    const ctx = canvas.getContext('2d');
    ctx.drawImage(pixelMap, 0, 0);
    // Label text height must be >= 5% of the shortest side (labeling rule); use 6% for margin.
    const fontSize = Math.max(18, Math.round(Math.min(width, height) * 0.06));
    ctx.font = `${fontSize}px sans-serif`;
    const label = tr('AI 生成');
    const pad = Math.round(fontSize * 0.5);
    const boxWidth = ctx.measureText(label).width + pad * 2;
    const boxHeight = fontSize + pad * 2;
    const x = width - boxWidth - pad;
    const y = height - boxHeight - pad;
    ctx.fillStyle = 'rgba(0,0,0,0.55)';
    ctx.fillRect(x, y, boxWidth, boxHeight);
    ctx.fillStyle = '#FFFFFF';
    ctx.textBaseline = 'middle';
    ctx.fillText(label, x + pad, y + boxHeight / 2);
    const labeled = ctx.getPixelMap(0, 0, width, height);
    const packer = image.createImagePacker();
    const packed = await packer.packing(labeled, { format: 'image/png', quality: 100 });
    // Implicit label: AIGC metadata in the file header (content attribute, producer, content id).
    const buffer = ImageActions.withAigcMetadata(packed, util.generateRandomUUID(false));
    const directory = `${context.cacheDir}/ai_label`;
    if (!fileIo.accessSync(directory)) {
      fileIo.mkdirSync(directory);
    }
    const outPath = `${directory}/labeled_${Date.now()}.png`;
    const file = fileIo.openSync(outPath, fileIo.OpenMode.CREATE | fileIo.OpenMode.READ_WRITE | fileIo.OpenMode.TRUNC);
    try {
      fileIo.writeSync(file.fd, buffer);
    } finally {
      fileIo.closeSync(file);
    }
    packer.release();
    labeled.release();
    pixelMap.release();
    source.release();
    return outPath;
  }

  /** Inserts a PNG tEXt chunk (keyword AIGC) before IEND; returns the original on any parse issue. */
  private static withAigcMetadata(png: ArrayBuffer, contentId: string): ArrayBuffer {
    try {
      const bytes = new Uint8Array(png);
      let offset = 8;
      let iend = -1;
      while (offset + 8 <= bytes.length) {
        const len = ((bytes[offset] << 24) | (bytes[offset + 1] << 16) |
          (bytes[offset + 2] << 8) | bytes[offset + 3]) >>> 0;
        const type = String.fromCharCode(bytes[offset + 4], bytes[offset + 5], bytes[offset + 6], bytes[offset + 7]);
        if (type === 'IEND') {
          iend = offset;
          break;
        }
        offset += 12 + len;
      }
      if (iend < 0) {
        return png;
      }
      const meta = JSON.stringify({
        Label: 'AI生成',
        ContentProducer: 'MNN Chat (com.alibaba.mnn.chat)',
        ProduceID: contentId,
        ContentPropagator: 'MNN Chat (com.alibaba.mnn.chat)',
        PropagateID: contentId,
        Timestamp: `${Date.now()}`
      });
      const valueBytes = new util.TextEncoder().encodeInto(meta);
      const keyword = 'AIGC';
      // iTXt (UTF-8 safe): keyword\0 compressionFlag compressionMethod language\0 translated\0 text
      const data = new Uint8Array(keyword.length + 5 + valueBytes.length);
      for (let i = 0; i < keyword.length; i++) {
        data[i] = keyword.charCodeAt(i);
      }
      data.set(valueBytes, keyword.length + 5);
      const crcInput = new Uint8Array(4 + data.length);
      crcInput[0] = 0x69; // i
      crcInput[1] = 0x54; // T
      crcInput[2] = 0x58; // X
      crcInput[3] = 0x74; // t
      crcInput.set(data, 4);
      const crc = ImageActions.crc32(crcInput);
      const chunk = new Uint8Array(12 + data.length);
      const view = new DataView(chunk.buffer);
      view.setUint32(0, data.length);
      chunk.set(crcInput, 4);
      view.setUint32(8 + data.length, crc);
      const out = new Uint8Array(bytes.length + chunk.length);
      out.set(bytes.subarray(0, iend), 0);
      out.set(chunk, iend);
      out.set(bytes.subarray(iend), iend + chunk.length);
      return out.buffer;
    } catch (error) {
      console.error(`[ImageActions] AIGC metadata insert failed: ${(error as Error).message}`);
      return png;
    }
  }

  private static crc32(buf: Uint8Array): number {
    let crc = 0xFFFFFFFF;
    for (let i = 0; i < buf.length; i++) {
      crc ^= buf[i];
      for (let k = 0; k < 8; k++) {
        crc = (crc >>> 1) ^ ((crc & 1) ? 0xEDB88320 : 0);
      }
    }
    return (crc ^ 0xFFFFFFFF) >>> 0;
  }

  private static extensionOf(path: string): string {
    const dot = path.lastIndexOf('.');
    const extension = dot >= 0 ? path.substring(dot + 1).toLowerCase() : '';
    if (extension === 'jpg' || extension === 'jpeg') {
      return 'jpg';
    }
    return extension === 'png' ? 'png' : 'jpg';
  }

  private static copyFile(sourcePath: string, targetUri: string): void {
    const source = fileIo.openSync(sourcePath, fileIo.OpenMode.READ_ONLY);
    let target: fileIo.File | undefined = undefined;
    try {
      target = fileIo.openSync(targetUri, fileIo.OpenMode.READ_WRITE | fileIo.OpenMode.TRUNC);
      const buffer = new ArrayBuffer(64 * 1024);
      while (true) {
        const read = fileIo.readSync(source.fd, buffer);
        if (read <= 0) {
          break;
        }
        fileIo.writeSync(target.fd, buffer, { length: read });
        if (read < buffer.byteLength) {
          break;
        }
      }
    } finally {
      fileIo.closeSync(source);
      if (target !== undefined) {
        fileIo.closeSync(target);
      }
    }
  }
}