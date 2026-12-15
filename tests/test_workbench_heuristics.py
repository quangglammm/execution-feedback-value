from feedback_value.runtime.envs.workbench import looks_empty, looks_like_error


def test_error_and_empty_heuristics():
    assert looks_like_error("Event not found.")
    assert looks_like_error("Status not valid. Please choose from: 'Qualified', 'Won', 'Lost', 'Lead'")
    assert looks_like_error("Missing task details.")
    assert looks_like_error("No search parameters provided.")
    assert not looks_like_error("Meeting notes: " + "the project failed review " * 20)  # long = data
    assert not looks_like_error('[{"event_name": "error review", "duration": "30"}]')  # JSON = data
    assert not looks_like_error("Email sent successfully.")
    assert looks_empty("[]") and looks_empty("{}") and looks_empty("No employee found with that name.")
    assert not looks_empty("event_id: 0001")
    assert not looks_empty("No search parameters provided.")  # that is an error, not "found nothing"
