/** Object-storage keys are ALWAYS built here from server-generated values. User input never reaches a key. */
export const TEMP_PREFIX = "tmp/";

export const tempKey = (workspaceId: string, uploadId: string) => `${TEMP_PREFIX}${workspaceId}/${uploadId}`;

/** Content-addressed: the same bytes in the same workspace always map to the same key. */
export const documentKey = (workspaceId: string, sha256Hex: string) => `documents/${workspaceId}/${sha256Hex}`;
