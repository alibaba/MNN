// Host unit tests for context_budget.hpp.
#include "context_budget.hpp"
#include <cstdio>
#include <cstdlib>

using namespace mls::context;
namespace {
int g_failures = 0;
#define EXPECT_TRUE(c) do { if (!(c)) { std::fprintf(stderr, "%s:%d: EXPECT_TRUE(%s)\n", __FILE__, __LINE__, #c); ++g_failures; } } while (0)
#define EXPECT_EQ(a, b) EXPECT_TRUE((a) == (b))

std::vector<Message> conv(int turns) {
    std::vector<Message> h{{"system", "sys"}};
    for (int i = 0; i < turns; ++i) { h.emplace_back("user", "u" + std::to_string(i)); h.emplace_back("assistant", "a" + std::to_string(i)); }
    return h;
}
int cost10(const Message&) { return 10; }

void testBudgetAndMedia() {
    EXPECT_EQ(clampLimit(0, 0), kDefaultContextLimit); EXPECT_EQ(clampLimit(8192, 4096), 4096);
    EXPECT_EQ(clampLimit(100, 0), kMinContextLimit); EXPECT_EQ(clampLimit(100, 128), 128);
    EXPECT_EQ(promptBudget(4096, 2048), 3072); EXPECT_EQ(promptBudget(4096, 128), 3968);
    EXPECT_EQ(promptBudget(256, 0), 255); EXPECT_TRUE(promptBudget(256, 100000) > 0);
    EXPECT_EQ(summaryTokens(1024), 128); EXPECT_EQ(summaryTokens(256), 64); EXPECT_EQ(summaryTokens(65536), 384);
    EXPECT_EQ(clampMediaTokens(0), kMinMediaTokens); EXPECT_EQ(clampMediaTokens(1 << 30), kMaxMediaTokens);
    EXPECT_EQ(countMediaMarkers("hi"), 0); EXPECT_EQ(countMediaMarkers("<img>a</img><img>b</img> <audio>c</audio><video>d</video>"), 4);
    EXPECT_EQ(replaceMediaTags("see <img>/a/b.jpg</img> and <audio>x.wav</audio><video>v</video>!"), std::string("see [image] and [audio][video]!"));
    EXPECT_EQ(replaceMediaTags("broken <img>/no/close"), std::string("broken [image]"));
    EXPECT_EQ(replaceMediaTags("plain"), std::string("plain"));
}

void testTrimAndKeep() {
    auto h = conv(3); h.emplace_back("user", "pending");
    EXPECT_EQ(trimOldest(h, 60, cost10), 2); EXPECT_EQ(h.size(), 6u); EXPECT_EQ(h[1].second, "u1"); EXPECT_TRUE(isUser(h[1]));
    EXPECT_EQ(trimOldest(h, 0, cost10), 4); EXPECT_EQ(h.size(), 2u); EXPECT_EQ(h[0].first, "system"); EXPECT_EQ(h[1].second, "pending");

    std::vector<Message> orphan{{"system", "s"}, {"user", "orphan"}, {"user", "pending"}};
    trimOldest(orphan, 0, cost10); EXPECT_EQ(orphan.size(), 2u); EXPECT_EQ(orphan[1].second, "pending");
    std::vector<Message> leadAsst{{"system", "s"}, {"assistant", "x"}, {"user", "u"}, {"assistant", "a"}, {"user", "pending"}};
    trimOldest(leadAsst, 30, cost10); EXPECT_TRUE(isUser(leadAsst[1])); EXPECT_EQ(leadAsst.back().second, "pending");
    auto fits = conv(2); fits.emplace_back("user", "p"); EXPECT_EQ(trimOldest(fits, 1000, cost10), 0); EXPECT_EQ(fits.size(), 6u);

    auto h4 = conv(4);
    EXPECT_EQ(keepStartIndex(h4, 2), 5u); EXPECT_EQ(keepStartIndex(h4, 4), 1u);
    EXPECT_EQ(keepStartIndex(h4, 5), 1u); EXPECT_EQ(keepStartIndex(conv(0), 2), 1u);
    EXPECT_EQ(keepStartWithinBudget(h4, 2, 40, cost10), 5u); EXPECT_EQ(keepStartWithinBudget(h4, 2, 25, cost10), 7u);
    EXPECT_EQ(keepStartWithinBudget(h4, 2, 5, cost10), 9u); EXPECT_EQ(keepStartWithinBudget(conv(1), 2, 100, cost10), 1u);
}

void testSummaryAndText() {
    auto h4 = conv(4);
    EXPECT_EQ(summaryWindowStart(h4, 9, 1000, cost10), 1u); EXPECT_EQ(summaryWindowStart(h4, 9, 40, cost10), 5u);
    EXPECT_EQ(summaryWindowStart(h4, 9, 25, cost10), 7u); EXPECT_EQ(summaryWindowStart(h4, 9, 5, cost10), 7u);
    EXPECT_EQ(summaryWindowStart(h4, 1, 100, cost10), 1u); EXPECT_TRUE(isUser(h4[summaryWindowStart(h4, 7, 30, cost10)]));
    const auto b = turnBoundaries(h4, 1, 7);
    EXPECT_EQ(b.size(), 3u); EXPECT_EQ(b[0], 3u); EXPECT_EQ(b[1], 5u); EXPECT_EQ(b[2], 7u);
    for (size_t end : b) EXPECT_TRUE(end == 7u || isUser(h4[end]));
    EXPECT_TRUE(turnBoundaries(h4, 5, 5).empty());

    std::vector<Message> media{{"system", "s"}, {"user", "<img>p</img>what"}, {"assistant", "a"}};
    EXPECT_EQ(buildTranscript(media, 1, 3), std::string("User: [image]what\nAssistant: a\n"));
    EXPECT_EQ(buildTranscript(conv(1), 1, 3), std::string("User: u0\nAssistant: a0\n"));
    const std::string first = buildSummaryRequest("", "T");
    EXPECT_TRUE(first.find("Existing memory") == std::string::npos); EXPECT_TRUE(first.find(kSummaryInstruction) != std::string::npos);
    EXPECT_TRUE(buildSummaryRequest("M", "T").find("Existing memory:\nM") != std::string::npos);
    EXPECT_EQ(systemWithSummary("sys", ""), std::string("sys")); EXPECT_TRUE(systemWithSummary("sys", "S").find(kSummaryHeader) != std::string::npos);
    EXPECT_EQ(removeThinking("<think>r</think>answer"), std::string("answer")); EXPECT_EQ(removeThinking("reasoning</think>\n\nanswer"), std::string("\n\nanswer"));
    EXPECT_EQ(removeThinking("plain"), std::string("plain")); EXPECT_EQ(removeThinking("<think>never closed"), std::string(""));
    EXPECT_EQ(trimWhitespace("  \n x y \n"), std::string("x y")); EXPECT_EQ(trimWhitespace(" \n "), std::string(""));
    EXPECT_EQ(removeAll("a<eop>b<eop>", "<eop>"), std::string("ab"));
}

void testUtf8AndUtf16() {
    const std::string han = "\xE4\xB8\xAD", emoji = "\xF0\x9F\x98\x80";
    uint32_t cp = 0;
    EXPECT_EQ(decodeUtf8("", 0, &cp), 0u); EXPECT_EQ(decodeUtf8("a", 5, &cp), 0u);
    EXPECT_EQ(sanitizeUtf8("ok" + han + emoji), "ok" + han + emoji); EXPECT_EQ(sanitizeUtf8("ab" + han.substr(0, 2)), std::string("ab"));
    EXPECT_EQ(sanitizeUtf8("a\xC0\xAF" "b"), std::string("ab")); EXPECT_EQ(sanitizeUtf8("a\xED\xA0\x80" "b"), std::string("ab"));
    EXPECT_EQ(sanitizeUtf8("a\xFF" "b"), std::string("ab")); EXPECT_EQ(utf8Prefix(han + han, 4), han); EXPECT_EQ(utf8Prefix("abc", 10), std::string("abc"));
    const std::u16string u16 = utf8ToUtf16("A" + emoji + "\xFF");
    EXPECT_EQ(u16.size(), 4u); EXPECT_EQ(u16[0], u'A'); EXPECT_EQ(u16[1], static_cast<char16_t>(0xD83D));
    EXPECT_EQ(u16[2], static_cast<char16_t>(0xDE00)); EXPECT_EQ(u16[3], static_cast<char16_t>(0xFFFD));
    const char16_t text[] = {u'A', 0x4E2D, 0xD83D, 0xDE00, 0xD800, u'B'};
    EXPECT_EQ(utf16ToUtf8(text, 6), std::string("A\xE4\xB8\xAD\xF0\x9F\x98\x80\xEF\xBF\xBD" "B"));
    EXPECT_EQ(utf16ToUtf8(text, 0), std::string()); EXPECT_EQ(utf16ToUtf8(nullptr, 5), std::string());
    const std::string round = "x" + emoji + "y"; const std::u16string r16 = utf8ToUtf16(round);
    EXPECT_EQ(utf16ToUtf8(r16.data(), r16.size()), round);
}
} // namespace

int main() {
    testBudgetAndMedia(); testTrimAndKeep(); testSummaryAndText(); testUtf8AndUtf16();
    if (g_failures != 0) { std::fprintf(stderr, "%d failure(s)\n", g_failures); return EXIT_FAILURE; }
    std::printf("context_budget_test: all passed\n");
    return EXIT_SUCCESS;
}
