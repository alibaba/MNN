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

class JinjaAddGenerationPromptTest : public MNNTestCase {
    bool run(int precision) override {
        jinja::Template tpl(
            "{% if not add_generation_prompt is defined %}DEF{% elif add_generation_prompt %}TRUE{% else %}FALSE{% endif %}");
        auto msgs = jinja::json::array();
        auto m = jinja::json::object();
        m["role"] = "user";
        m["content"] = "hi";
        msgs.push_back(m);
        MNNTEST_ASSERT(tpl.apply_chat_template(msgs, false, jinja::json::array(), jinja::json::object()) == "FALSE");
        MNNTEST_ASSERT(tpl.apply_chat_template(msgs, true, jinja::json::array(), jinja::json::object()) == "TRUE");
        return true;
    }
};

MNNTestSuiteRegister(JinjaAddGenerationPromptTest, "llm/jinja_add_generation_prompt");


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


class JinjaSetBlockTest : public MNNTestCase {
    bool run(int precision) override {
        auto context = jinja::json::object();
        MNNTEST_ASSERT(jinja::Template("{% set x %}hello{% endset %}[{{ x }}]").render(context) == "[hello]");
        MNNTEST_ASSERT(jinja::Template("{% set x %}{% for i in [1, 2] %}{{ i }}{% endfor %}{% endset %}{{ x }}")
                           .render(context) == "12");
        return true;
    }
};

MNNTestSuiteRegister(JinjaSetBlockTest, "llm/jinja_set_block");

class JinjaSelectAttrTest : public MNNTestCase {
    bool run(int precision) override {
        auto context = jinja::json::parse(
            "{\"messages\":[{\"role\":\"user\",\"content\":\"a\"},{\"role\":\"assistant\",\"content\":\"\"},"
            "{\"role\":\"tool\",\"content\":\"b\"},{\"role\":\"user\",\"content\":\"c\"}]}");
        auto render = [&](const char* source) { return jinja::Template(source).render(context); };
        MNNTEST_ASSERT(render("{{ messages | selectattr('role', 'equalto', 'user') | map(attribute='content') | join(',') }}")
                       == "a,c");
        MNNTEST_ASSERT(render("{{ messages | selectattr('role', '==', 'tool') | list | length }}") == "1");
        MNNTEST_ASSERT(render("{{ messages | rejectattr('role', 'equalto', 'user') | list | length }}") == "2");
        MNNTEST_ASSERT(render("{{ messages | selectattr('content') | list | length }}") == "3");
        MNNTEST_ASSERT(render("{{ messages | rejectattr('content') | map(attribute='role') | join(',') }}") == "assistant");
        MNNTEST_ASSERT(render("{{ messages | selectattr('tool_calls', 'defined') | list | length }}") == "0");
        // Ministral-8B-Instruct-2410 places the tools before the last user message found this way.
        MNNTEST_ASSERT(render("{% set users = messages | selectattr('role', 'equalto', 'user') | list %}"
                              "{{ users[-1]['content'] }}") == "c");
        return true;
    }
};

MNNTestSuiteRegister(JinjaSelectAttrTest, "llm/jinja_selectattr");
