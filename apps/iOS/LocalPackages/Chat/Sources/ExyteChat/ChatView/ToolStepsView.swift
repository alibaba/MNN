import SwiftUI

/// One tool call keeps the same card as it moves from running to its outcome.
@available(iOS 17.0, *)
struct ToolStepView: View {
    let step: ToolStep
    @State private var expanded = false

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 8) {
                Image(systemName: icon(step.kind))
                Text(step.title)
                    .fontWeight(.medium)
                    .foregroundColor(Color(uiColor: .label))
                Spacer(minLength: 4)
                status(step.status)
            }
            .font(.system(size: 14))
            if !step.detail.isEmpty {
                Button {
                    expanded.toggle()
                } label: {
                    Text(step.detail)
                        .lineLimit(expanded ? nil : 2)
                        .multilineTextAlignment(.leading)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .buttonStyle(.plain)
            }
            if !step.result.isEmpty { Text(step.result) }
        }
        .font(.system(size: 12))
        .foregroundColor(Color(uiColor: .secondaryLabel))
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .background(RoundedRectangle(cornerRadius: 12).fill(Color.secondary.opacity(0.08)))
        .overlay(RoundedRectangle(cornerRadius: 12).stroke(Color.secondary.opacity(0.15), lineWidth: 1))
        .opacity(step.status == .skipped ? 0.65 : 1)
        .accessibilityElement(children: .contain)
    }

    @ViewBuilder
    private func status(_ status: ToolStep.Status) -> some View {
        switch status {
        case .running: ProgressView().controlSize(.mini)
        case .done: Image(systemName: "checkmark.circle.fill").foregroundColor(.green).font(.system(size: 13))
        case .failed: Image(systemName: "xmark.circle.fill").foregroundColor(.red).font(.system(size: 13))
        case .skipped: Image(systemName: "minus.circle").foregroundColor(.secondary).font(.system(size: 13))
        }
    }

    private func icon(_ kind: ToolStep.Kind) -> String {
        switch kind {
        case .search: "magnifyingglass"
        case .browse: "doc.text"
        case .time: "clock"
        case .memory: "bookmark"
        case .calculate: "function"
        case .other: "wrench"
        }
    }
}
