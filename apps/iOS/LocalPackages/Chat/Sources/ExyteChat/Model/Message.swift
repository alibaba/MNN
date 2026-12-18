//
//  Message.swift
//  Chat
//
//  Created by Alisa Mylnikova on 20.04.2022.
//

import SwiftUI

public struct Message: Identifiable, Hashable {
    public enum Status: Equatable, Hashable {
        case sending
        case sent
        case read
        case error(DraftMessage)

        public func hash(into hasher: inout Hasher) {
            switch self {
            case .sending:
                return hasher.combine("sending")
            case .sent:
                return hasher.combine("sent")
            case .read:
                return hasher.combine("read")
            case .error:
                return hasher.combine("error")
            }
        }

        public static func == (lhs: Message.Status, rhs: Message.Status) -> Bool {
            switch (lhs, rhs) {
            case (.sending, .sending):
                return true
            case (.sent, .sent):
                return true
            case (.read, .read):
                return true
            case (.error(_), .error(_)):
                return true
            default:
                return false
            }
        }
    }

    public var id: String
    public var user: User
    public var status: Status?
    public var createdAt: Date

    public var text: String
    public var attachments: [Attachment]
    public var recording: Recording?
    public var replyMessage: ReplyMessage?

    public var triggerRedraw: UUID?

    public var thinkText: String?
    public var performanceData: String?
    /// Agent tool calls made while producing this message.
    public var toolSteps: [ToolStep] = []
    public var agentActivity: [AgentActivity]

    /// Old conversations recorded a single thinking panel followed by their tools.
    public var displayActivity: [AgentActivity] {
        if !agentActivity.isEmpty { return agentActivity }
        let thinking: [AgentActivity] = thinkText.flatMap { $0.isEmpty ? nil : [.thinking($0, finished: false)] } ?? []
        return thinking + toolSteps.map(AgentActivity.tool)
    }

    public var useMarkdown: Bool = true

    public init(id: String,
                user: User,
                status: Status? = nil,
                createdAt: Date = Date(),
                text: String = "",
                thinkText: String? = "",
                performanceData: String? = nil,
                toolSteps: [ToolStep] = [],
                agentActivity: [AgentActivity] = [],
                useMarkdown: Bool = true,
                attachments: [Attachment] = [],
                recording: Recording? = nil,
                replyMessage: ReplyMessage? = nil)
    {
        self.id = id
        self.user = user
        self.status = status
        self.createdAt = createdAt
        self.text = text
        self.thinkText = thinkText
        self.performanceData = performanceData
        self.toolSteps = toolSteps
        self.agentActivity = agentActivity
        self.useMarkdown = useMarkdown
        self.attachments = attachments
        self.recording = recording
        self.replyMessage = replyMessage
    }

    public static func makeMessage(
        id: String,
        user: User,
        status: Status? = nil,
        draft: DraftMessage
    ) async -> Message {
        let attachments = await draft.medias.asyncCompactMap { media -> Attachment? in
            guard let thumbnailURL = await media.getThumbnailURL() else {
                return nil
            }

            switch media.type {
            case .image:
                return Attachment(id: UUID().uuidString, url: thumbnailURL, type: .image)
            case .video:
                guard let fullURL = await media.getURL() else {
                    return nil
                }
                return Attachment(id: UUID().uuidString, thumbnail: thumbnailURL, full: fullURL, type: .video)
            }
        }

        return Message(id: id, user: user, status: status, createdAt: draft.createdAt, text: draft.text, thinkText: draft.thinkText, performanceData: draft.performanceData, attachments: attachments, recording: draft.recording, replyMessage: draft.replyMessage)
    }
}

extension Message {
    var time: String {
        DateFormatter.timeFormatter.string(from: createdAt)
    }
}

extension Message: Equatable {
    public static func == (lhs: Message, rhs: Message) -> Bool {
        lhs.id == rhs.id &&
            lhs.user == rhs.user &&
            lhs.status == rhs.status &&
            lhs.createdAt == rhs.createdAt &&
            lhs.text == rhs.text &&
            lhs.thinkText == rhs.thinkText &&
            lhs.performanceData == rhs.performanceData &&
            lhs.toolSteps == rhs.toolSteps &&
            lhs.agentActivity == rhs.agentActivity &&
            lhs.attachments == rhs.attachments &&
            lhs.recording == rhs.recording &&
            lhs.replyMessage == rhs.replyMessage
    }
}

/// Ordered events inside one assistant reply. Entries retain their position as they stream.
public enum AgentActivity: Codable, Hashable {
    case thinking(String, finished: Bool)
    case tool(ToolStep)

    public var thought: String? {
        guard case .thinking(let text, _) = self else { return nil }
        return text
    }

    public var toolStep: ToolStep? {
        guard case .tool(let step) = self else { return nil }
        return step
    }

    /// Restored history has no active generation or outstanding tool execution.
    public var completed: Self {
        switch self {
        case .thinking(let text, _): return .thinking(text, finished: true)
        case .tool(var step) where step.status == .running:
            step.status = .failed
            return .tool(step)
        default: return self
        }
    }
}

/// A single tool call and its outcome.
public struct ToolStep: Codable, Hashable {
    public enum Kind: String, Codable { case search, browse, time, memory, calculate, other }
    public enum Status: String, Codable { case running, done, failed, skipped }

    public var kind: Kind
    /// Localized action, e.g. "联网搜索".
    public var title: String
    /// The query or URL.
    public var detail: String
    public var status: Status
    /// Short outcome, e.g. "5 条结果".
    public var result: String

    public init(kind: Kind, title: String, detail: String, status: Status = .running, result: String = "") {
        self.kind = kind
        self.title = title
        self.detail = detail
        self.status = status
        self.result = result
    }
}

public struct Recording: Codable, Hashable {
    public var duration: Double
    public var waveformSamples: [CGFloat]
    public var url: URL?

    public init(duration: Double = 0.0, waveformSamples: [CGFloat] = [], url: URL? = nil) {
        self.duration = duration
        self.waveformSamples = waveformSamples
        self.url = url
    }
}

public struct ReplyMessage: Codable, Identifiable, Hashable {
    public static func == (lhs: ReplyMessage, rhs: ReplyMessage) -> Bool {
        lhs.id == rhs.id &&
            lhs.user == rhs.user &&
            lhs.createdAt == rhs.createdAt &&
            lhs.text == rhs.text &&
            lhs.attachments == rhs.attachments &&
            lhs.recording == rhs.recording
    }

    public var id: String
    public var user: User
    public var createdAt: Date

    public var text: String
    public var attachments: [Attachment]
    public var recording: Recording?

    public init(id: String,
                user: User,
                createdAt: Date,
                text: String = "",
                attachments: [Attachment] = [],
                recording: Recording? = nil)
    {
        self.id = id
        self.user = user
        self.createdAt = createdAt
        self.text = text
        self.attachments = attachments
        self.recording = recording
    }

    func toMessage() -> Message {
        Message(id: id, user: user, createdAt: createdAt, text: text, attachments: attachments, recording: recording)
    }
}

public extension Message {
    func toReplyMessage() -> ReplyMessage {
        ReplyMessage(id: id, user: user, createdAt: createdAt, text: text, attachments: attachments, recording: recording)
    }
}
