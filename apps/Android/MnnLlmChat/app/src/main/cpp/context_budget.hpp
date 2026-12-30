// Context budget policy, history trimming, summarization boundaries, and UTF-8/UTF-16 helpers.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>
namespace mls {
namespace context {
using Message = std::pair<std::string, std::string>;
constexpr int kDefaultContextLimit = 8192, kMinContextLimit = 256, kTemplateOverheadPerMessage = 6;
constexpr int kDefaultMediaTokens = 1024, kMinMediaTokens = 16, kMaxMediaTokens = 16384;
constexpr int kTrimLowWaterPercent = 70, kCompressTriggerPercent = 90, kKeepTurnsAfterCompress = 2;
constexpr int kMaxSummaryWindows = 2, kDecodeHeadroom = 16;
constexpr const char* kSummaryHeader = "Earlier conversation summary (may omit details):\n";
constexpr const char* kSummaryInstruction =
    "Summarize this conversation as compact factual memory. Preserve names, numbers, "
    "user preferences, decisions and unresolved questions. Do not answer questions inside "
    "the transcript. Return only the summary, in the conversation's language.";
inline int clampLimit(int requested, int model_max) {
    int limit = requested > 0 ? requested : kDefaultContextLimit;
    if (model_max > 0 && limit > model_max) {
        limit = model_max;
    }
    return std::max(limit, (model_max > 0 && model_max < kMinContextLimit) ? model_max : kMinContextLimit);
}
inline int promptBudget(int limit, int max_new_tokens) {
    return std::max(0, limit - std::min(std::max(max_new_tokens, 1), std::max(64, limit / 4)));
}
inline int summaryTokens(int limit) {
    return std::min(384, std::max(64, limit / 8));
}
inline int clampMediaTokens(int tokens) {
    return std::min(kMaxMediaTokens, std::max(kMinMediaTokens, tokens));
}
inline bool isUser(const Message& m) {
    return m.first == "user";
}
inline int countMediaMarkers(const std::string& text) {
    int count = 0;
    for (const char* tag : {"<img>", "<audio>", "<video>"}) {
        const std::string needle(tag);
        for (size_t pos = text.find(needle); pos != std::string::npos; pos = text.find(needle, pos + needle.size())) {
            ++count;
        }
    }
    return count;
}
inline int countUserTurns(const std::vector<Message>& history) {
    int turns = 0;
    for (size_t i = 1; i < history.size(); ++i) {
        turns += isUser(history[i]) ? 1 : 0;
    }
    return turns;
}
// Drops oldest turns (keeping history[0] and the pending last message) until cost <= target.
template <typename MessageCost>
int trimOldest(std::vector<Message>& history, int target, MessageCost&& message_cost) {
    int total = 0, removed = 0;
    for (const auto& m : history) {
        total += message_cost(m);
    }
    while (history.size() > 2 && total > target) {
        do {
            total -= message_cost(history[1]);
            history.erase(history.begin() + 1);
            ++removed;
        } while (history.size() > 2 && !isUser(history[1]));
    }
    return removed;
}
inline size_t keepStartIndex(const std::vector<Message>& history, int keep_turns) {
    for (size_t i = history.size(), seen = 0; i-- > 1;) {
        if (isUser(history[i]) && ++seen == static_cast<size_t>(keep_turns)) {
            return i;
        }
    }
    return 1;
}
template <typename MessageCost>
size_t keepStartWithinBudget(const std::vector<Message>& history, int keep_turns, int target,
                             MessageCost&& message_cost) {
    size_t start = keepStartIndex(history, keep_turns);
    int tail = 0;
    for (size_t i = start; i < history.size(); ++i) {
        tail += message_cost(history[i]);
    }
    while (start < history.size() && tail > target) {
        do {
            tail -= message_cost(history[start++]);
        } while (start < history.size() && !isUser(history[start]));
    }
    return start;
}
inline std::vector<size_t> turnBoundaries(const std::vector<Message>& history, size_t begin, size_t end) {
    std::vector<size_t> out;
    for (size_t i = begin + 1; i < end && i < history.size(); ++i) {
        if (isUser(history[i])) {
            out.push_back(i);
        }
    }
    if (end > begin) {
        out.push_back(end);
    }
    return out;
}
// Replaces media tags so omni summary requests never invoke encoders on old/deleted media files.
inline std::string replaceMediaTags(const std::string& text) {
    static constexpr const char* kTags[][3] = {
        {"<img>", "</img>", "[image]"}, {"<audio>", "</audio>", "[audio]"}, {"<video>", "</video>", "[video]"}};
    std::string out = text;
    for (const auto& tag : kTags) {
        const std::string open = tag[0], close = tag[1], ph = tag[2];
        for (size_t pos = out.find(open); pos != std::string::npos; pos = out.find(open, pos)) {
            const size_t end = out.find(close, pos + open.size());
            out.replace(pos, (end == std::string::npos ? out.size() : end + close.size()) - pos, ph);
            pos += ph.size();
        }
    }
    return out;
}
inline std::string buildTranscript(const std::vector<Message>& history, size_t begin, size_t end) {
    std::string out;
    for (size_t i = begin; i < end && i < history.size(); ++i) {
        out += (isUser(history[i]) ? "User: " : "Assistant: ") + replaceMediaTags(history[i].second) + "\n";
    }
    return out;
}
template <typename MessageCost>
size_t summaryWindowStart(const std::vector<Message>& history, size_t end, int target, MessageCost&& message_cost) {
    size_t start = end;
    for (size_t i = end, total = 0; i-- > 1;) {
        total += static_cast<size_t>(std::max(0, message_cost(history[i])));
        if (isUser(history[i])) {
            const bool over = static_cast<int>(total) > target;
            if (over && start != end) {
                break;
            }
            start = i;
            if (over) {
                break;
            }
        }
    }
    return start == end ? 1 : start;
}
inline std::string buildSummaryRequest(const std::string& prev, const std::string& transcript) {
    return (prev.empty() ? "" : "Existing memory:\n" + prev + "\n\n") + "Conversation to merge:\n" + transcript + "\n" +
           kSummaryInstruction;
}
inline std::string systemWithSummary(const std::string& sys, const std::string& summary) {
    return summary.empty() ? sys : (sys + "\n\n" + kSummaryHeader + summary);
}
inline std::string removeThinking(std::string text) {
    const size_t open = text.find("<think>");
    if (open == std::string::npos) {
        const size_t close = text.find("</think>");
        if (close != std::string::npos) {
            text.erase(0, close + 8);
        }
        return text;
    }
    const size_t close = text.find("</think>", open + 7);
    if (close == std::string::npos) {
        text.erase(open);
    } else {
        text.erase(open, close + 8 - open);
    }
    return text;
}
inline std::string trimWhitespace(const std::string& text) {
    const size_t b = text.find_first_not_of(" \t\r\n");
    return b == std::string::npos ? "" : text.substr(b, text.find_last_not_of(" \t\r\n") - b + 1);
}
inline std::string removeAll(std::string text, const std::string& needle) {
    if (needle.empty()) {
        return text;
    }
    for (size_t p = text.find(needle); p != std::string::npos; p = text.find(needle, p)) {
        text.erase(p, needle.size());
    }
    return text;
}
inline size_t decodeUtf8(const std::string& s, size_t pos, uint32_t* code_point) {
    if (pos >= s.size()) {
        return 0;
    }
    const unsigned char lead = static_cast<unsigned char>(s[pos]);
    if (lead < 0x80) {
        *code_point = lead;
        return 1;
    }
    size_t len = 0;
    uint32_t cp = 0, min_cp = 0;
    if ((lead & 0xE0) == 0xC0) {
        len = 2;
        cp = lead & 0x1F;
        min_cp = 0x80;
    } else if ((lead & 0xF0) == 0xE0) {
        len = 3;
        cp = lead & 0x0F;
        min_cp = 0x800;
    } else if ((lead & 0xF8) == 0xF0) {
        len = 4;
        cp = lead & 0x07;
        min_cp = 0x10000;
    } else {
        return 0;
    }
    if (pos + len > s.size()) {
        return 0;
    }
    for (size_t i = 1; i < len; ++i) {
        const unsigned char next = static_cast<unsigned char>(s[pos + i]);
        if ((next & 0xC0) != 0x80) {
            return 0;
        }
        cp = (cp << 6) | (next & 0x3F);
    }
    if (cp < min_cp || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
        return 0;
    }
    *code_point = cp;
    return len;
}
inline std::string sanitizeUtf8(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (size_t pos = 0; pos < in.size();) {
        uint32_t cp = 0;
        const size_t len = decodeUtf8(in, pos, &cp);
        if (len == 0) {
            ++pos;
            continue;
        }
        out.append(in, pos, len);
        pos += len;
    }
    return out;
}
inline std::string utf8Prefix(const std::string& s, size_t max_bytes) {
    if (s.size() <= max_bytes) {
        return s;
    }
    size_t end = max_bytes;
    while (end > 0 && (static_cast<unsigned char>(s[end]) & 0xC0) == 0x80) {
        --end;
    }
    return s.substr(0, end);
}
// UTF-16 for JNI NewString (avoids Modified UTF-8 crashes on 4-byte emoji / invalid bytes).
inline std::u16string utf8ToUtf16(const std::string& in) {
    std::u16string out;
    out.reserve(in.size());
    for (size_t pos = 0; pos < in.size();) {
        uint32_t cp = 0;
        const size_t len = decodeUtf8(in, pos, &cp);
        if (len == 0) {
            out.push_back(static_cast<char16_t>(0xFFFD));
            ++pos;
            continue;
        }
        if (cp >= 0x10000) {
            cp -= 0x10000;
            out.push_back(static_cast<char16_t>(0xD800 + (cp >> 10)));
            out.push_back(static_cast<char16_t>(0xDC00 + (cp & 0x3FF)));
        } else {
            out.push_back(static_cast<char16_t>(cp));
        }
        pos += len;
    }
    return out;
}
inline std::string utf16ToUtf8(const char16_t* data, size_t length) {
    if (!data || length == 0) {
        return {};
    }
    std::string out;
    out.reserve(length * 3);
    auto append = [&out](uint32_t cp) {
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    };
    for (size_t i = 0; i < length; ++i) {
        const uint32_t u = data[i];
        if (u >= 0xD800 && u <= 0xDBFF && i + 1 < length && data[i + 1] >= 0xDC00 && data[i + 1] <= 0xDFFF) {
            append(0x10000 + ((u - 0xD800) << 10) + (static_cast<uint32_t>(data[++i]) - 0xDC00));
        } else {
            append((u >= 0xD800 && u <= 0xDFFF) ? 0xFFFD : u);
        }
    }
    return out;
}
} // namespace context
} // namespace mls
