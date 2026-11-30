import { initializeApp } from 'firebase/app';
import {
  getAuth,
  GoogleAuthProvider,
  onAuthStateChanged,
  signInWithPopup,
  signOut,
  type User
} from 'firebase/auth';
import {
  doc,
  getDoc,
  getDocFromServer,
  getFirestore,
  onSnapshot,
  serverTimestamp,
  setDoc,
  updateDoc
} from 'firebase/firestore';
import firebaseConfig from '../firebase-applet-config.json';

export const ADMIN_EMAIL = 'munish.world@gmail.com';
export const STORYBOARD_DOC_PATH = 'settings/storyboard';

const app = initializeApp(firebaseConfig);
export const auth = getAuth(app);
export const db = firebaseConfig.firestoreDatabaseId
  ? getFirestore(app, firebaseConfig.firestoreDatabaseId)
  : getFirestore(app);

const googleProvider = new GoogleAuthProvider();
googleProvider.setCustomParameters({ prompt: 'select_account' });

export enum OperationType {
  CREATE = 'create',
  UPDATE = 'update',
  DELETE = 'delete',
  LIST = 'list',
  GET = 'get',
  WRITE = 'write'
}

export interface FirestoreErrorInfo {
  error: string;
  operationType: OperationType;
  path: string | null;
  authInfo: {
    userId?: string | null;
    email?: string | null;
    emailVerified?: boolean | null;
    isAnonymous?: boolean | null;
    tenantId?: string | null;
    providerInfo?: {
      providerId?: string | null;
      email?: string | null;
    }[];
  };
}

export function handleFirestoreError(
  error: unknown,
  operationType: OperationType,
  path: string | null
): never {
  const errInfo: FirestoreErrorInfo = {
    error: error instanceof Error ? error.message : String(error),
    authInfo: {
      userId: auth.currentUser?.uid,
      email: auth.currentUser?.email,
      emailVerified: auth.currentUser?.emailVerified,
      isAnonymous: auth.currentUser?.isAnonymous,
      tenantId: auth.currentUser?.tenantId,
      providerInfo:
        auth.currentUser?.providerData?.map((provider) => ({
          providerId: provider.providerId,
          email: provider.email
        })) || []
    },
    operationType,
    path
  };
  console.error('Firestore Error: ', JSON.stringify(errInfo));
  throw new Error(JSON.stringify(errInfo));
}

async function testConnection() {
  try {
    await getDocFromServer(doc(db, 'test', 'connection'));
  } catch (error) {
    if (error instanceof Error && error.message.includes('the client is offline')) {
      console.error('Please check your Firebase configuration.');
    }
  }
}
void testConnection();

export async function checkIsAdmin(user: User | null): Promise<boolean> {
  if (!user || !user.emailVerified) {
    return false;
  }
  if (user.email?.toLowerCase() === ADMIN_EMAIL.toLowerCase()) {
    return true;
  }
  try {
    const adminSnap = await getDoc(doc(db, 'admins', user.uid));
    return adminSnap.exists();
  } catch {
    return false;
  }
}

export async function signInWithAdminGoogle(): Promise<User> {
  const credential = await signInWithPopup(auth, googleProvider);
  return credential.user;
}

export async function signOutAdmin(): Promise<void> {
  await signOut(auth);
}

export function subscribeToAuth(callback: (user: User | null) => void): () => void {
  return onAuthStateChanged(auth, callback);
}

export function subscribeStoryboardPins(
  onPinsUpdate: (pinnedIds: string[] | null) => void,
  onSyncError?: (message: string) => void
): () => void {
  const ref = doc(db, 'settings', 'storyboard');
  return onSnapshot(
    ref,
    (snapshot) => {
      if (!snapshot.exists()) {
        onPinsUpdate(null);
        return;
      }
      const data = snapshot.data();
      if (Array.isArray(data?.pinnedIds)) {
        const cleanIds = data.pinnedIds.filter((id): id is string => typeof id === 'string');
        onPinsUpdate(cleanIds);
      }
    },
    (error) => {
      try {
        handleFirestoreError(error, OperationType.GET, STORYBOARD_DOC_PATH);
      } catch (wrapped) {
        onSyncError?.(wrapped instanceof Error ? wrapped.message : 'Unable to sync pinned projects.');
      }
    }
  );
}

export async function saveStoryboardPins(pinnedIds: string[], user: User): Promise<void> {
  const ref = doc(db, 'settings', 'storyboard');
  let exists = false;
  try {
    const current = await getDoc(ref);
    exists = current.exists();
  } catch (error) {
    handleFirestoreError(error, OperationType.GET, STORYBOARD_DOC_PATH);
  }

  try {
    if (exists) {
      await updateDoc(ref, {
        pinnedIds,
        updatedByUid: user.uid,
        updatedAt: serverTimestamp()
      });
    } else {
      await setDoc(ref, {
        pinnedIds,
        updatedByUid: user.uid,
        createdAt: serverTimestamp(),
        updatedAt: serverTimestamp()
      });
    }
  } catch (error) {
    handleFirestoreError(
      error,
      exists ? OperationType.UPDATE : OperationType.CREATE,
      STORYBOARD_DOC_PATH
    );
  }
}
