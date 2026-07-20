for event in [{'summarize': None}]:
    for node_name, state_update in event.items():
        if "retrieved_context" in state_update:
            pass
