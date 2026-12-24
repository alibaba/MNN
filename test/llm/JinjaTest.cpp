#include "MNNTestSuite.h"
#include "tokenizer/jinja.hpp"

class JinjaDefaultTest : public MNNTestCase {
    bool run(int precision) override {
        // Expected values follow Python Jinja2's default Undefined environment.
        const struct {
            const char* context;
            const char* expected;
            const char* booleanExpected;
        } cases[] = {
            {"{}", "fallback", "fallback"},
            {"{\"value\":null}", "None", "fallback"},
            {"{\"value\":false}", "False", "fallback"},
            {"{\"value\":0}", "0", "fallback"},
            {"{\"value\":\"\"}", "", "fallback"},
            {"{\"value\":[]}", "[]", "fallback"},
            {"{\"value\":{}}", "{}", "fallback"},
            {"{\"value\":\"text\"}", "text", "text"},
        };
        for (const auto& item : cases) {
            auto context = jinja::json::parse(item.context);
            MNNTEST_ASSERT(jinja::Template("{{ value | default('fallback') | string }}").render(context) == item.expected);
            MNNTEST_ASSERT(jinja::Template("{{ value | d('fallback') | string }}").render(context) == item.expected);
            MNNTEST_ASSERT(jinja::Template("{{ value | default('fallback', true) | string }}").render(context)
                           == item.booleanExpected);
            MNNTEST_ASSERT(jinja::Template("{{ value | default(boolean=true, default_value='fallback') | string }}")
                           .render(context) == item.booleanExpected);
        }
        auto context = jinja::json::object();
        context["obj"] = jinja::json::object();
        MNNTEST_ASSERT(jinja::Template("{{ missing | default }}").render(context).empty());
        MNNTEST_ASSERT(jinja::Template("{{ missing | string }}").render(context).empty());
        MNNTEST_ASSERT(jinja::Template("{{ 'a' ~ missing ~ 'b' }}").render(context) == "ab");
        MNNTEST_ASSERT(jinja::Template("{{ [missing] | string }}").render(context) == "[Undefined]");
        MNNTEST_ASSERT(jinja::Template("{{ obj.missing | default('fallback') }}").render(context) == "fallback");
        MNNTEST_ASSERT(jinja::Template("{{ obj.get('missing') | default('fallback') | string }}").render(context) == "None");
        const char* thinking = "{% set enable_thinking = enable_thinking | default(true) %}"
                               "{% if enable_thinking %}<think>{% endif %}";
        MNNTEST_ASSERT(jinja::Template(thinking).render(context) == "<think>");
        context["enable_thinking"] = false;
        MNNTEST_ASSERT(jinja::Template(thinking).render(context).empty());
        return true;
    }
};

MNNTestSuiteRegister(JinjaDefaultTest, "llm/jinja_default");

class JinjaTupleTest : public MNNTestCase {
    bool run(int precision) override {
        auto context = jinja::json::parse("{\"role\":\"user\",\"content\":\"hello\"}");
        MNNTEST_ASSERT(jinja::Template("{{ () | length }}").render(context) == "0");
        MNNTEST_ASSERT(jinja::Template("{{ ('user',) | length }}").render(context) == "1");
        MNNTEST_ASSERT(jinja::Template("{{ ('system', 'user',) | length }}").render(context) == "2");
        MNNTEST_ASSERT(jinja::Template("{{ ('user') }}").render(context) == "user");
        MNNTEST_ASSERT(jinja::Template("{% if role in ('system', 'user') %}{{ content }}{% endif %}")
                           .render(context) == "hello");
        MNNTEST_ASSERT(jinja::Template("{% if role not in ('assistant', 'tool') %}{{ content }}{% endif %}")
                           .render(context) == "hello");
        MNNTEST_ASSERT(jinja::Template("{% if role in ('system', 'assistant') %}unexpected{% endif %}")
                           .render(context).empty());
        return true;
    }
};

MNNTestSuiteRegister(JinjaTupleTest, "llm/jinja_tuple");

class JinjaFirstLastTest : public MNNTestCase {
    bool run(int precision) override {
        auto context = jinja::json::parse(
            "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"tool\",\"content\":\"20C\"}]}");
        MNNTEST_ASSERT(jinja::Template("{{ (messages | first).role }}").render(context) == "user");
        MNNTEST_ASSERT(jinja::Template("{{ (messages | last)['content'] }}").render(context) == "20C");
        MNNTEST_ASSERT(jinja::Template("{{ [1, 2, 3] | first }}{{ [1, 2, 3] | last }}").render(context) == "13");
        MNNTEST_ASSERT(jinja::Template("{% if [] | first is defined %}x{% endif %}").render(context).empty());
        // Unsloth's Mistral-Small-3.2 template checks the last message this way before placing the tools.
        MNNTEST_ASSERT(jinja::Template("{% if (messages | last)['role'] == 'tool' %}tool{% endif %}").render(context)
                       == "tool");
        return true;
    }
};

MNNTestSuiteRegister(JinjaFirstLastTest, "llm/jinja_first_last");
