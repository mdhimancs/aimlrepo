# Firestore Security Specification (ML Case Studies Admin Access)

## Data Invariants
1. Public viewers can read `/settings/storyboard` so interview showcases load the admin-curated pinned projects without requiring sign-in, and no PII (such as admin email) is stored on `/settings/storyboard`.
2. Only a verified admin (`email_verified == true` matching the provisioned admin email or having a document at `/admins/$(request.auth.uid)`) may create or update `/settings/storyboard`.
3. `pinnedIds` is strictly bounded (`<= 30` entries) and validated for string element type; `updatedByUid` must match `request.auth.uid`; `createdAt` is immutable after creation and matches `request.time`; `updatedAt` matches `request.time`.
4. `/admins/{adminUid}` cannot be created, updated, deleted, or listed from client SDKs to prevent self-assigned privilege escalation or admin enumeration.
5. All other Firestore paths default-deny read and write.

## Adversarial Payloads ("Dirty Dozen")
1. Unauthenticated create on `/settings/storyboard` -> `PERMISSION_DENIED`.
2. Authenticated non-admin create/update on `/settings/storyboard` -> `PERMISSION_DENIED`.
3. Spoofed admin email with `email_verified: false` attempting update -> `PERMISSION_DENIED`.
4. Shadow update adding ghost field `isAdminOverride: true` to `/settings/storyboard` -> `PERMISSION_DENIED`.
5. Oversized `pinnedIds` list (`31` elements) -> `PERMISSION_DENIED`.
6. Non-string element `[123]` in `pinnedIds` -> `PERMISSION_DENIED`.
7. Spoofed `updatedByUid` not equal to `request.auth.uid` -> `PERMISSION_DENIED`.
8. Backdated client timestamp on `createdAt` or `updatedAt` -> `PERMISSION_DENIED`.
9. Mutating `createdAt` on an existing `/settings/storyboard` update -> `PERMISSION_DENIED`.
10. Oversized document ID (`> 128` chars or invalid characters) under `/settings/{settingId}` -> `PERMISSION_DENIED`.
11. Self-registration write to `/admins/{myUid}` -> `PERMISSION_DENIED`.
12. Collection `list` query on `/admins` -> `PERMISSION_DENIED`.
