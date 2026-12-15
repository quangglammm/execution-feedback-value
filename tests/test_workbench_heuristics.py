from feedback_value.runtime.envs.workbench import looks_empty, looks_like_error


def test_error_and_empty_heuristics():
    assert looks_like_error("Event not found.")
    assert not looks_like_error("Meeting notes: " + "the project failed review " * 10)  # long = data
    assert looks_empty("[]") and looks_empty("No events found.")
    assert not looks_empty("event_id: 0001")
