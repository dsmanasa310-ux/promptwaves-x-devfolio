# Security Specification — epoch Firestore Rules

## 1. Data Invariants
1. User private profile (`/users/{userId}/private/profile`) contains PII (`email`, `displayName`) and is readable/writable strictly by the verified owner (`request.auth.uid == userId && request.auth.token.email_verified == true`).
2. `uid` and `createdAt` are immutable after creation; `createdAt` and `updatedAt` must equal `request.time`.
3. Collection `list` queries are disabled (`allow list: if false`) on `/users/{userId}/private/{docId}` and `/users/{userId}/workspaces/{workspaceId}` to prevent scraping.
4. No shadow/ghost fields are allowed (`keys().hasOnly(...)` on create and `affectedKeys().hasOnly(...)` on update).
5. String lengths and integer bounds strictly match `firebase-blueprint.json`.

## 2. Adversarial Payloads Tested
1. Unauthenticated read on `/users/uid1/private/profile` -> `PERMISSION_DENIED`
2. Unverified email (`email_verified == false`) write on `/users/uid1/private/profile` -> `PERMISSION_DENIED`
3. Cross-user read on `/users/uid2/private/profile` as `uid1` -> `PERMISSION_DENIED`
4. Identity spoofing (`uid: "uid2"`) when writing `/users/uid1/private/profile` -> `PERMISSION_DENIED`
5. Shadow field injection (`isAdmin: true`) on create -> `PERMISSION_DENIED`
6. Shadow field injection (`role: "admin"`) on update -> `PERMISSION_DENIED`
7. Forged `createdAt` timestamp (not `request.time`) -> `PERMISSION_DENIED`
8. Mutating immutable `createdAt` or `uid` during update -> `PERMISSION_DENIED`
9. Oversized `displayName` (>100 chars) -> `PERMISSION_DENIED`
10. Invalid `theme` enum value (`"neon"`) -> `PERMISSION_DENIED`
11. Out-of-bounds `maxPositionPct` (99) on `/users/uid1/workspaces/default` -> `PERMISSION_DENIED`
12. `list` query on `/users/uid1/private` -> `PERMISSION_DENIED`
