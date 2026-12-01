// Collapsible tool-steps panel for agent mode, modeled on ReasoningPanel.ets.
import { tr } from '../services/I18n';
import { ToolStep, ToolStatus } from '../services/agent/AgentTypes';

@Component
export struct ToolStepsPanel {
  @Prop steps: ToolStep[];
  @State private expanded: boolean = true;

  private statusText(s: ToolStatus): string {
    switch (s) {
      case ToolStatus.RUNNING: return tr('运行中');
      case ToolStatus.DONE: return tr('完成');
      case ToolStatus.FAILED: return tr('失败');
      case ToolStatus.SKIPPED: return tr('跳过');
      default: return '';
    }
  }

  build() {
    Column({ space: 6 }) {
      Text(tr('工具调用'))
        .fontSize(13)
        .fontColor($r('app.color.text_secondary'))
        .width('100%')
        .onClick(() => {
          this.expanded = !this.expanded;
        })
      if (this.expanded) {
        Column({ space: 4 }) {
          ForEach(this.steps, (step: ToolStep) => {
            Column({ space: 2 }) {
              Row({ space: 6 }) {
                Text(step.title)
                  .fontSize(13)
                  .fontColor($r('app.color.text_secondary'))
                Text(this.statusText(step.status))
                  .fontSize(11)
                  .fontColor($r('app.color.text_hint'))
              }
              .width('100%')
              if (step.detail.length > 0) {
                Text(step.detail)
                  .fontSize(12)
                  .fontColor($r('app.color.text_hint'))
                  .maxLines(2)
                  .textOverflow({ overflow: TextOverflow.Ellipsis })
                  .width('100%')
              }
              if (step.result.length > 0) {
                Text(step.result)
                  .fontSize(12)
                  .fontColor($r('app.color.text_hint'))
                  .maxLines(3)
                  .textOverflow({ overflow: TextOverflow.Ellipsis })
                  .width('100%')
              }
            }
            .width('100%')
            .alignItems(HorizontalAlign.Start)
          }, (step: ToolStep, idx: number) => idx + '-' + step.title + '-' + step.status)
        }
        .width('100%')
        .padding({ left: 12 })
        .border({ width: { left: 3 }, color: $r('app.color.divider') })
      }
    }
    .width('100%')
    .alignItems(HorizontalAlign.Start)
  }
}
