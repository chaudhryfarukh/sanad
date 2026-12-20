from __future__ import annotations

import pytest


@pytest.fixture
def leave_policy_md() -> bytes:
    return """# سياسة الإجازات

## الإجازة السنوية

يستحق الموظف إجازة سنوية مدتها ٢١ يوماً مدفوعة الأجر. وتزيد إلى ٣٠ يوماً بعد خمس سنوات
من الخدمة المتصلة. يجب تقديم طلب الإجازة عبر نظام Workday قبل أسبوعين على الأقل.

## الإجازة المرضية

تُمنح الإجازة المرضية بموجب تقرير طبي معتمد. الثلاثون يوماً الأولى بأجر كامل.

## Remote work

Employees may work remotely two days a week with manager approval.
""".encode()
