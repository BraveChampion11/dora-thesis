TOOL_SCHEMAS = {
    # CALENDAR
    "create_event": {
        "required": {"title": str, "date": str, "time": str},
        "optional": {"description": str, "location": str},
    },
    "list_events": {
        "required": {},
        "optional": {"date": str},
    },
    "update_event": {
        "required": {"event_id": str},
        "optional": {
            "title": str, "date": str, "time": str,
            "description": str, "location": str
        },
    },
    "delete_event": {
        "required": {"event_id": str},
        "optional": {},
    },
    "search_events": {
        "required": {"query": str},
        "optional": {"date": str},
    },

    # REMINDERS
    "create_reminder": {
        "required": {"title": str, "date": str, "time": str},
        "optional": {"description": str},
    },
    "list_reminders": {
        "required": {},
        "optional": {"date": str},
    },
    "update_reminder": {
        "required": {"reminder_id": str},
        "optional": {
            "title": str, "date": str, "time": str,
            "description": str
        },
    },
    "complete_reminder": {
        "required": {"reminder_id": str},
        "optional": {},
    },
    "delete_reminder": {
        "required": {"reminder_id": str},
        "optional": {},
    },

    # NOTES
    "create_note": {
        "required": {"title": str, "content": str},
        "optional": {},
    },
    "read_note": {
        "required": {"note_id": str},
        "optional": {},
    },
    "update_note": {
        "required": {"note_id": str},
        "optional": {"title": str, "content": str},
    },
    "delete_note": {
        "required": {"note_id": str},
        "optional": {},
    },
    "search_notes": {
        "required": {"query": str},
        "optional": {},
    },

    # TASKS
    "create_task": {
        "required": {"title": str},
        "optional": {
            "description": str,
            "due_date": str,
            "priority": str
        },
    },
    "list_tasks": {
        "required": {},
        "optional": {"priority": str},
    },
    "update_task": {
        "required": {"task_id": str},
        "optional": {
            "title": str,
            "description": str,
            "due_date": str,
            "priority": str
        },
    },
    "complete_task": {
        "required": {"task_id": str},
        "optional": {},
    },
    "delete_task": {
        "required": {"task_id": str},
        "optional": {},
    },

    # FILES
    "list_files": {
        "required": {},
        "optional": {"directory": str},
    },
    "search_files": {
        "required": {"query": str},
        "optional": {"directory": str, "file_type": str},
    },
    "read_file": {
        "required": {"file_path": str},
        "optional": {},
    },
    "move_file": {
        "required": {"source_path": str, "destination_path": str},
        "optional": {},
    },
    "rename_file": {
        "required": {"file_path": str, "new_name": str},
        "optional": {},
    },
}