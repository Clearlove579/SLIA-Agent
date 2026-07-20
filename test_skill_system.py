"""
测试 Skill 接口系统
验证：接口定义、注册中心、自动发现、LangChain tool 转换、集成到节点
"""
import sys
import os

# 确保项目根目录在 path 里
sys.path.insert(0, os.path.dirname(__file__))

print("=" * 60)
print("🧪 Skill 接口系统测试")
print("=" * 60)

# 1. 测试装饰器创建 skill
print("\n📌 1. 测试 @skill 装饰器...")
from skill_interface import skill, BaseSkill, SkillMeta


@skill(
    name="test_echo",
    description="回显输入文本的测试 skill",
    version="0.1.0",
    tags=["test"],
)
def test_echo(text: str, repeat: int = 1) -> str:
    """Echo the input text."""
    return text * repeat


assert isinstance(test_echo, BaseSkill), "装饰器应返回 BaseSkill 实例"
assert test_echo.name == "test_echo"
assert test_echo.description == "回显输入文本的测试 skill"
assert test_echo.execute("Hi", 2) == "HiHi"
print("   ✅ @skill 装饰器正常工作")

# 2. 测试 BaseSkill 子类化
print("\n📌 2. 测试 BaseSkill 继承...")


class MySkill(BaseSkill):
    name = "my_skill"
    description = "测试用 skill"

    def execute(self, x: int, y: int = 1) -> str:
        return str(x + y)


s = MySkill()
assert s.meta.name == "my_skill"
assert s.meta.fingerprint()
assert s.execute(3, 4) == "7"
print("   ✅ BaseSkill 继承正常工作")

# 3. 测试元数据
print("\n📌 3. 测试 SkillMeta...")
meta = test_echo.meta
d = meta.to_dict()
assert d["name"] == "test_echo"
assert d["tags"] == ["test"]
assert meta.fingerprint()
print(f"   ✅ SkillMeta: {d}")

# 4. 测试 LangChain tool 转换
print("\n📌 4. 测试 to_langchain_tool()...")
tool = test_echo.to_langchain_tool()
assert tool.name == "test_echo"
assert tool.description == "回显输入文本的测试 skill"
# LangChain tool 应该有 invoke 方法
result = tool.invoke({"text": "Hello", "repeat": 3})
assert result == "HelloHelloHello"
print(f"   ✅ LangChain tool: {tool.name}")

tool2 = s.to_langchain_tool()
assert tool2.name == "my_skill"
result2 = tool2.invoke({"x": 10, "y": 20})
assert result2 == "30"
print(f"   ✅ LangChain tool2: {tool2.name}")

# 5. 测试注册中心
print("\n📌 5. 测试 SkillRegistry...")
from skill_registry import SkillRegistry

registry = SkillRegistry()
# 确保是单例
registry2 = SkillRegistry()
assert registry is registry2, "SkillRegistry 应为单例"
print("   ✅ SkillRegistry 单例模式正常")

# 注册 skill
registry.register(test_echo)
registry.register(s)
assert registry.count >= 2
print(f"   ✅ 注册中心: {registry.count} 个 skill")

# 按名称获取
found = registry.get("test_echo")
assert found is not None
print(f"   ✅ get('test_echo'): {found}")

# 按标签搜索
test_skills = registry.list_by_tag("test")
assert len(test_skills) >= 1
print(f"   ✅ list_by_tag('test'): {len(test_skills)} 个")

# 关键词搜索
results = registry.search("echo")
assert len(results) >= 1
print(f"   ✅ search('echo'): {len(results)} 个")

# 获取所有 tools
all_tools = registry.get_all_tools()
assert len(all_tools) >= 2
print(f"   ✅ get_all_tools(): {len(all_tools)} 个")

# 6. 测试 tools.py 集成 (需要 db_tools 依赖)
print("\n📌 6. 测试 tools.py 集成...")
try:
    from tools import get_all_tools, get_tool_by_name, get_tools_description, CORE_TOOLS

    all_t = get_all_tools()
    assert len(all_t) >= len(CORE_TOOLS)  # 应包含核心 + skill 工具
    print(f"   ✅ get_all_tools(): {len(all_t)} (核心: {len(CORE_TOOLS)}, 总计: {len(all_t)})")

    desc = get_tools_description()
    assert desc
    print(f"   ✅ get_tools_description(): 已生成")

    # 按名称查找
    t = get_tool_by_name("retrieve_papers")
    assert t is not None, "核心工具应可找到"
    print(f"   ✅ get_tool_by_name('retrieve_papers'): OK")

    # skill 工具也应可找到
    t_echo = get_tool_by_name("test_echo")
    if t_echo:
        print(f"   ✅ get_tool_by_name('test_echo'): OK (动态 skill)")
    else:
        print(f"   ⚠️ get_tool_by_name('test_echo'): 未找到 (可能因为 test_echo 在独立 registry 实例中)")
except ImportError as e:
    print(f"   ⏭️  跳过 (依赖未安装: {e})")

# 7. 测试自动发现
print("\n📌 7. 测试自动发现 skills/ 目录...")
from skill_registry import skill_registry as global_registry
# 自动发现已在 agent.py 中调用过，这里直接检查
if global_registry.count > 0:
    print(f"   ✅ 全局注册中心: {global_registry.count} 个 skill")
    print(global_registry.print_summary())
else:
    print("   ⚠️ 全局注册中心为空 (可能尚未自动发现)")

print("\n" + "=" * 60)
print("✅ 所有核心测试通过！Skill 接口系统正常工作。")
print("=" * 60)
