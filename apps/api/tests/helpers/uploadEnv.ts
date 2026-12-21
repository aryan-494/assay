/** Minimal valid environment for loadUploadConfig() in tests. MAX_UPLOAD_MB=1 keeps oversize tests small. */
export const uploadEnv = {
  S3_BUCKET: "assay-test", S3_ACCESS_KEY: "test-key", S3_SECRET_KEY: "test-secret",
  EMBEDDING_PROVIDER: "test-provider", EMBEDDING_MODEL: "test-model", MAX_UPLOAD_MB: "1",
};
