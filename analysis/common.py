"""Shared, language-aware rules for test/doc files and test commands (v2, 2026-12-14).

v1 (used for the first python_spring2026 results) only knew Python conventions.
v2 adds Go, Java/Kotlin, JS/TS, Ruby, PHP, C#, Rust and C/C++ conventions.
"""
import re

TEST_DIRS = ("/tests/", "/test/", "/__tests__/", "/spec/")
TEST_SUFFIXES = (
    "_test.py", "_test.go", "test.java", "tests.java", "test.kt", "tests.kt",
    "test.cs", "tests.cs", "_spec.rb", "_test.rb", "test.php", "_test.rs",
    "_test.cc", "_test.cpp", "_test.c",
)
TEST_INFIXES = (".test.", ".spec.")  # foo.test.ts, foo.spec.js
DOC_SUFFIXES = (".md", ".rst", ".txt", ".adoc")

TEST_RE = re.compile(
    r"\b(pytest|py\.test|unittest|nosetests|tox|nox|make test|make check|manage\.py test|runtests"
    r"|go test|cargo test|npm test|npm run test|yarn test|pnpm test|jest|vitest|mocha"
    r"|mvn test|mvnw test|gradle test|gradlew test|rspec|rake test|phpunit|dotnet test|ctest|bazel test)\b")


def is_test_path(p):
    p = p.lower()
    name = p.rsplit("/", 1)[-1]
    return (any(d in "/" + p for d in TEST_DIRS) or name.startswith("test_") or name == "conftest.py"
            or name.endswith(TEST_SUFFIXES) or any(i in name for i in TEST_INFIXES))


def is_doc_path(p):
    return p.lower().endswith(DOC_SUFFIXES) or "/docs/" in "/" + p.lower()
