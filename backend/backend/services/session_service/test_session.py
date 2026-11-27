from services.session_service.session_manager import SessionManager

manager = SessionManager(host="localhost", port=6379)

# 1️⃣ Create session
session = manager.create_session(
    user_a="user_1",
    user_b="user_2",
    source_lang="en",
    target_lang="ur"
)

print("Created Session:")
print(session)

session_id = session["session_id"]

# 2️⃣ Get session
retrieved = manager.get_session(session_id)
print("\nRetrieved Session:")
print(retrieved)

# 3️⃣ Update session
updated = manager.update_session(session_id, {"state": "paused"})
print("\nUpdated Session:")
print(updated)
