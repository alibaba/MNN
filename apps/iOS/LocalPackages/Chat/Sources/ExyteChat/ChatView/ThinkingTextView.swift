import SwiftUI
import UIKit

/// Scrollable thinking text with persistent layout and a capped viewport.
struct ThinkingTextView: UIViewRepresentable {
    let text: String
    let maximumHeight: CGFloat
    let followEnd: Bool

    func makeUIView(context: Context) -> TextView {
        let view = TextView(usingTextLayoutManager: false)
        view.isEditable = false
        view.isSelectable = false
        view.backgroundColor = .clear
        view.textContainerInset = .zero
        view.textContainer.lineFragmentPadding = 0
        view.contentInsetAdjustmentBehavior = .never
        view.delegate = view
        view.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        return view
    }

    func updateUIView(_ view: TextView, context: Context) {
        view.followEnd = followEnd
        view.apply(text)
    }

    func sizeThatFits(_ proposal: ProposedViewSize, uiView view: TextView, context: Context) -> CGSize? {
        guard let width = proposal.width, width.isFinite, width > 0 else { return nil }
        return CGSize(width: width, height: view.height(for: width, maximum: maximumHeight))
    }

    final class TextView: UITextView, UITextViewDelegate {
        var followEnd = false
        private var readerScrolledAway = false
        private var previous = ""
        private var cappedSize: CGSize?

        func apply(_ text: String) {
            guard previous.utf8.count != text.utf8.count || !previous.utf8.elementsEqual(text.utf8) else { return }
            let appending = text.utf8.starts(with: previous.utf8)
            let start = appending ? text.utf8.index(text.utf8.startIndex, offsetBy: previous.utf8.count) : text.startIndex
            let addition = NSAttributedString(string: String(decoding: text.utf8[start...], as: UTF8.self),
                                              attributes: [.font: UIFont.systemFont(ofSize: 13),
                                                           .foregroundColor: UIColor.label.withAlphaComponent(0.8)])
            if appending {
                textStorage.append(addition)
            } else {
                cappedSize = nil
                textStorage.setAttributedString(addition)
            }
            previous = text
            invalidateIntrinsicContentSize()
            setNeedsLayout()
        }

        func height(for width: CGFloat, maximum: CGFloat) -> CGFloat {
            if let cappedSize, cappedSize.width == width, cappedSize.height >= maximum { return maximum }
            let measured = ceil(super.sizeThatFits(CGSize(width: width, height: .greatestFiniteMagnitude)).height)
            if measured >= maximum {
                cappedSize = CGSize(width: width, height: maximum)
                return maximum
            }
            return measured
        }

        override var contentSize: CGSize {
            didSet {
                if contentSize.height != oldValue.height && followEnd && !readerScrolledAway {
                    setNeedsLayout()
                }
            }
        }

        override func layoutSubviews() {
            super.layoutSubviews()
            guard followEnd, !readerScrolledAway, !isTracking, !isDecelerating,
                  bounds.height > 0 else { return }
            let bottom = max(0, contentSize.height - bounds.height)
            if abs(contentOffset.y - bottom) > 0.5 {
                setContentOffset(CGPoint(x: 0, y: bottom), animated: false)
            }
        }

        func scrollViewWillBeginDragging(_ scrollView: UIScrollView) {
            readerScrolledAway = true
        }

        func scrollViewDidEndDragging(_ scrollView: UIScrollView, willDecelerate decelerate: Bool) {
            if !decelerate { updateFollowing() }
        }

        func scrollViewDidEndDecelerating(_ scrollView: UIScrollView) { updateFollowing() }

        private func updateFollowing() {
            readerScrolledAway = contentOffset.y + bounds.height < contentSize.height - 2
        }
    }
}
