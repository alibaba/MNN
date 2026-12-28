import Foundation

/// A switch is useful only if the engine renders different assistant prefixes.
/// Fixed-reasoning templates can still pre-open a block without offering a switch.
struct ThinkingTemplate {
    private(set) var supportsSwitch = false
    private(set) var defaultEnabled = false
    private var openWhenOn = false
    private var openWhenOff = false

    init() {}

    init(render: () -> String?, setEnabled: (Bool) -> Void) {
        guard let original = render() else { return }
        setEnabled(false)
        let off = render()
        setEnabled(true)
        let on = render()

        let opened = { (prefix: String?) in
            prefix?.trimmingCharacters(in: .whitespacesAndNewlines).hasSuffix("<think>") == true
        }
        supportsSwitch = on != nil && off != nil && on != off
        defaultEnabled = supportsSwitch ? original != off : opened(original)
        openWhenOn = opened(supportsSwitch ? on : original)
        openWhenOff = opened(supportsSwitch ? off : original)
        setEnabled(defaultEnabled)
    }

    func preopensThinking(enabled: Bool) -> Bool {
        enabled ? openWhenOn : openWhenOff
    }
}
