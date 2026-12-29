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

class JinjaMultiplicativeTest : public MNNTestCase {
    bool run(int precision) override {
        auto context = jinja::json::parse(
            "{\"messages\":[{\"role\":\"user\",\"content\":\"a\"},{\"role\":\"assistant\",\"content\":\"b\"}]}");
        auto render = [&](const char* source) { return jinja::Template(source).render(context); };
        MNNTEST_ASSERT(render("{{ 2 * 3 }}|{{ 7 % 3 }}|{{ 7 // 2 }}|{{ 1 + 2 * 3 }}|{{ 10 - 4 % 3 }}") == "6|1|3|7|9");
        MNNTEST_ASSERT(render("{{ -7 % 3 }}|{{ 7 % -3 }}|{{ -7 // 2 }}") == "2|-2|-4");
        MNNTEST_ASSERT(render("{{ messages | length * 2 }}") == "4");
        // The alternation check of Llama-2, Mistral and Nemotron templates.
        MNNTEST_ASSERT(render("{% for message in messages %}"
                              "{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}bad{% else %}ok{% endif %}"
                              "{% endfor %}") == "okok");
        return true;
    }
};

MNNTestSuiteRegister(JinjaMultiplicativeTest, "llm/jinja_multiplicative");
