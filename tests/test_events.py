"""Tests for the event bus."""

from spp.core.events import Event, EventBus, Topics


class TestEventBus:
    def test_publish_subscribe(self):
        bus = EventBus()
        received = []

        def handler(event: Event):
            received.append(event)

        bus.subscribe("test.topic", handler)
        bus.publish("test.topic", {"key": "value"})

        assert len(received) == 1
        assert received[0].topic == "test.topic"
        assert received[0].data["key"] == "value"

    def test_multiple_handlers(self):
        bus = EventBus()
        results = []

        bus.subscribe("t", lambda e: results.append("a"))
        bus.subscribe("t", lambda e: results.append("b"))
        bus.publish("t")

        assert results == ["a", "b"]

    def test_no_subscribers(self):
        bus = EventBus()
        bus.publish("nobody.listening")  # Should not raise

    def test_unsubscribe(self):
        bus = EventBus()
        results = []

        def handler(event: Event):
            results.append(1)

        bus.subscribe("t", handler)
        bus.unsubscribe("t", handler)
        bus.publish("t")

        assert results == []

    def test_handler_exception_does_not_break_others(self):
        bus = EventBus()
        results = []

        def bad_handler(event: Event):
            raise RuntimeError("oops")

        def good_handler(event: Event):
            results.append("ok")

        bus.subscribe("t", bad_handler)
        bus.subscribe("t", good_handler)
        bus.publish("t")

        assert results == ["ok"]

    def test_history(self):
        bus = EventBus()
        bus.publish("a")
        bus.publish("b")

        assert len(bus.history) == 2
        assert bus.history[0].topic == "a"
        assert bus.history[1].topic == "b"

    def test_clear(self):
        bus = EventBus()
        bus.subscribe("t", lambda e: None)
        bus.publish("t")
        bus.clear()

        assert len(bus.history) == 0


class TestTopics:
    def test_topics_are_strings(self):
        assert isinstance(Topics.KILL_SWITCH_ACTIVATED, str)
        assert Topics.ORDER_FILLED == "order.filled"
