"""The report byte budget applies to the JSON body that Cloud receives."""

import asyncio

from tests.core.test_managed_settings_controller import FakeCloud, _controller

from cayu import CayuApp
from cayu.managed_settings import MAX_REPORT_BYTES, list_setting


def test_unicode_refusal_reasons_fit_the_report_on_the_wire():
    sizes = []

    class MeasuringCloud(FakeCloud):
        def __call__(self, request):
            if request.method == "POST":
                sizes.append(len(request.content))
            return super().__call__(request)

    async def scenario():
        cloud = MeasuringCloud()
        settings = [
            list_setting(f"labels_{i}", label="Labels", item_pattern="[a-z]+") for i in range(120)
        ]
        # A Cloud treating these as v1 strings can return items the app refuses.
        cloud.values = {f"app.{s.key}": "東京" * 50 for s in settings}
        app = CayuApp(enable_logging=False, managed_settings=_controller(cloud))
        try:
            app.declare_settings(settings)
            await app.start_managed_settings()
            assert len(sizes) == 1
            assert sizes[0] <= MAX_REPORT_BYTES
        finally:
            await app.aclose()

    asyncio.run(scenario())
