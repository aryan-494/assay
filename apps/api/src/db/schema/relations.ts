import { relations } from "drizzle-orm/relations";
import { users, refreshTokens, workspaces, jobs, documents, indexConfigs, chunks, chunkEmbeddings, conversations, messages, queryRuns, runSteps, llmCalls, semanticCache, evalDatasets, evalCases, evalCaseEvidence, experiments, evalRuns, evalCaseResults, judgeLabels, auditLog, workspaceMembers, embeddingCache, messageFeedback, documentIndexStatus, idempotencyKeys, messageCitations } from "./tables";

export const refreshTokensRelations = relations(refreshTokens, ({one, many}) => ({
	user: one(users, {
		fields: [refreshTokens.userId],
		references: [users.id]
	}),
	refreshToken: one(refreshTokens, {
		fields: [refreshTokens.replacedBy],
		references: [refreshTokens.id],
		relationName: "refreshTokens_replacedBy_refreshTokens_id"
	}),
	refreshTokens: many(refreshTokens, {
		relationName: "refreshTokens_replacedBy_refreshTokens_id"
	}),
}));

export const usersRelations = relations(users, ({many}) => ({
	refreshTokens: many(refreshTokens),
	workspaces: many(workspaces),
	documents: many(documents),
	conversations: many(conversations),
	evalDatasets: many(evalDatasets),
	evalCases: many(evalCases),
	experiments: many(experiments),
	judgeLabels: many(judgeLabels),
	auditLogs: many(auditLog),
	workspaceMembers: many(workspaceMembers),
	messageFeedbacks: many(messageFeedback),
}));

export const workspacesRelations = relations(workspaces, ({one, many}) => ({
	user: one(users, {
		fields: [workspaces.createdBy],
		references: [users.id]
	}),
	jobs: many(jobs),
	documents: many(documents),
	indexConfigs: many(indexConfigs),
	chunks: many(chunks),
	chunkEmbeddings: many(chunkEmbeddings),
	conversations: many(conversations),
	messages: many(messages),
	queryRuns: many(queryRuns),
	runSteps: many(runSteps),
	llmCalls: many(llmCalls),
	semanticCaches: many(semanticCache),
	evalDatasets: many(evalDatasets),
	evalCases: many(evalCases),
	evalCaseEvidences: many(evalCaseEvidence),
	experiments: many(experiments),
	evalRuns: many(evalRuns),
	evalCaseResults: many(evalCaseResults),
	judgeLabels: many(judgeLabels),
	auditLogs: many(auditLog),
	workspaceMembers: many(workspaceMembers),
	embeddingCaches: many(embeddingCache),
	messageFeedbacks: many(messageFeedback),
	documentIndexStatuses: many(documentIndexStatus),
	idempotencyKeys: many(idempotencyKeys),
	messageCitations: many(messageCitations),
}));

export const jobsRelations = relations(jobs, ({one, many}) => ({
	workspace: one(workspaces, {
		fields: [jobs.workspaceId],
		references: [workspaces.id]
	}),
	llmCalls: many(llmCalls),
}));

export const documentsRelations = relations(documents, ({one, many}) => ({
	workspace: one(workspaces, {
		fields: [documents.workspaceId],
		references: [workspaces.id]
	}),
	user: one(users, {
		fields: [documents.uploadedBy],
		references: [users.id]
	}),
	chunks: many(chunks),
	evalCaseEvidences: many(evalCaseEvidence),
	documentIndexStatuses: many(documentIndexStatus),
	messageCitations: many(messageCitations),
}));

export const indexConfigsRelations = relations(indexConfigs, ({one, many}) => ({
	workspace: one(workspaces, {
		fields: [indexConfigs.workspaceId],
		references: [workspaces.id]
	}),
	chunks: many(chunks),
	chunkEmbeddings: many(chunkEmbeddings),
	queryRuns: many(queryRuns),
	semanticCaches: many(semanticCache),
	evalRuns: many(evalRuns),
	documentIndexStatuses: many(documentIndexStatus),
}));

export const chunksRelations = relations(chunks, ({one, many}) => ({
	workspace: one(workspaces, {
		fields: [chunks.workspaceId],
		references: [workspaces.id]
	}),
	document: one(documents, {
		fields: [chunks.documentId],
		references: [documents.id]
	}),
	indexConfig: one(indexConfigs, {
		fields: [chunks.indexConfigId],
		references: [indexConfigs.id]
	}),
	chunkEmbeddings: many(chunkEmbeddings),
	messageCitations: many(messageCitations),
}));

export const chunkEmbeddingsRelations = relations(chunkEmbeddings, ({one}) => ({
	chunk: one(chunks, {
		fields: [chunkEmbeddings.chunkId],
		references: [chunks.id]
	}),
	workspace: one(workspaces, {
		fields: [chunkEmbeddings.workspaceId],
		references: [workspaces.id]
	}),
	indexConfig: one(indexConfigs, {
		fields: [chunkEmbeddings.indexConfigId],
		references: [indexConfigs.id]
	}),
}));

export const conversationsRelations = relations(conversations, ({one, many}) => ({
	workspace: one(workspaces, {
		fields: [conversations.workspaceId],
		references: [workspaces.id]
	}),
	user: one(users, {
		fields: [conversations.createdBy],
		references: [users.id]
	}),
	messages: many(messages),
	queryRuns: many(queryRuns),
}));

export const messagesRelations = relations(messages, ({one, many}) => ({
	workspace: one(workspaces, {
		fields: [messages.workspaceId],
		references: [workspaces.id]
	}),
	conversation: one(conversations, {
		fields: [messages.conversationId],
		references: [conversations.id]
	}),
	queryRuns: many(queryRuns),
	evalCases: many(evalCases),
	messageFeedbacks: many(messageFeedback),
	messageCitations: many(messageCitations),
}));

export const queryRunsRelations = relations(queryRuns, ({one, many}) => ({
	workspace: one(workspaces, {
		fields: [queryRuns.workspaceId],
		references: [workspaces.id]
	}),
	conversation: one(conversations, {
		fields: [queryRuns.conversationId],
		references: [conversations.id]
	}),
	message: one(messages, {
		fields: [queryRuns.messageId],
		references: [messages.id]
	}),
	indexConfig: one(indexConfigs, {
		fields: [queryRuns.indexConfigId],
		references: [indexConfigs.id]
	}),
	runSteps: many(runSteps),
	llmCalls: many(llmCalls),
	evalCaseResults: many(evalCaseResults),
}));

export const runStepsRelations = relations(runSteps, ({one}) => ({
	workspace: one(workspaces, {
		fields: [runSteps.workspaceId],
		references: [workspaces.id]
	}),
	queryRun: one(queryRuns, {
		fields: [runSteps.runId],
		references: [queryRuns.id]
	}),
}));

export const llmCallsRelations = relations(llmCalls, ({one}) => ({
	workspace: one(workspaces, {
		fields: [llmCalls.workspaceId],
		references: [workspaces.id]
	}),
	queryRun: one(queryRuns, {
		fields: [llmCalls.runId],
		references: [queryRuns.id]
	}),
	job: one(jobs, {
		fields: [llmCalls.jobId],
		references: [jobs.id]
	}),
}));

export const semanticCacheRelations = relations(semanticCache, ({one}) => ({
	workspace: one(workspaces, {
		fields: [semanticCache.workspaceId],
		references: [workspaces.id]
	}),
	indexConfig: one(indexConfigs, {
		fields: [semanticCache.indexConfigId],
		references: [indexConfigs.id]
	}),
}));

export const evalDatasetsRelations = relations(evalDatasets, ({one, many}) => ({
	workspace: one(workspaces, {
		fields: [evalDatasets.workspaceId],
		references: [workspaces.id]
	}),
	user: one(users, {
		fields: [evalDatasets.createdBy],
		references: [users.id]
	}),
	evalCases: many(evalCases),
	experiments: many(experiments),
	evalRuns: many(evalRuns),
}));

export const evalCasesRelations = relations(evalCases, ({one, many}) => ({
	workspace: one(workspaces, {
		fields: [evalCases.workspaceId],
		references: [workspaces.id]
	}),
	evalDataset: one(evalDatasets, {
		fields: [evalCases.datasetId],
		references: [evalDatasets.id]
	}),
	user: one(users, {
		fields: [evalCases.reviewedBy],
		references: [users.id]
	}),
	message: one(messages, {
		fields: [evalCases.sourceMessageId],
		references: [messages.id]
	}),
	evalCaseEvidences: many(evalCaseEvidence),
	evalCaseResults: many(evalCaseResults),
}));

export const evalCaseEvidenceRelations = relations(evalCaseEvidence, ({one}) => ({
	workspace: one(workspaces, {
		fields: [evalCaseEvidence.workspaceId],
		references: [workspaces.id]
	}),
	evalCase: one(evalCases, {
		fields: [evalCaseEvidence.caseId],
		references: [evalCases.id]
	}),
	document: one(documents, {
		fields: [evalCaseEvidence.documentId],
		references: [documents.id]
	}),
}));

export const experimentsRelations = relations(experiments, ({one, many}) => ({
	workspace: one(workspaces, {
		fields: [experiments.workspaceId],
		references: [workspaces.id]
	}),
	evalDataset: one(evalDatasets, {
		fields: [experiments.datasetId],
		references: [evalDatasets.id]
	}),
	user: one(users, {
		fields: [experiments.createdBy],
		references: [users.id]
	}),
	evalRuns: many(evalRuns),
}));

export const evalRunsRelations = relations(evalRuns, ({one, many}) => ({
	workspace: one(workspaces, {
		fields: [evalRuns.workspaceId],
		references: [workspaces.id]
	}),
	evalDataset: one(evalDatasets, {
		fields: [evalRuns.datasetId],
		references: [evalDatasets.id]
	}),
	experiment: one(experiments, {
		fields: [evalRuns.experimentId],
		references: [experiments.id]
	}),
	indexConfig: one(indexConfigs, {
		fields: [evalRuns.indexConfigId],
		references: [indexConfigs.id]
	}),
	evalRun: one(evalRuns, {
		fields: [evalRuns.baselineRunId],
		references: [evalRuns.id],
		relationName: "evalRuns_baselineRunId_evalRuns_id"
	}),
	evalRuns: many(evalRuns, {
		relationName: "evalRuns_baselineRunId_evalRuns_id"
	}),
	evalCaseResults: many(evalCaseResults),
}));

export const evalCaseResultsRelations = relations(evalCaseResults, ({one, many}) => ({
	queryRun: one(queryRuns, {
		fields: [evalCaseResults.queryRunId],
		references: [queryRuns.id]
	}),
	workspace: one(workspaces, {
		fields: [evalCaseResults.workspaceId],
		references: [workspaces.id]
	}),
	evalRun: one(evalRuns, {
		fields: [evalCaseResults.evalRunId],
		references: [evalRuns.id]
	}),
	evalCase: one(evalCases, {
		fields: [evalCaseResults.evalCaseId],
		references: [evalCases.id]
	}),
	judgeLabels: many(judgeLabels),
}));

export const judgeLabelsRelations = relations(judgeLabels, ({one}) => ({
	workspace: one(workspaces, {
		fields: [judgeLabels.workspaceId],
		references: [workspaces.id]
	}),
	evalCaseResult: one(evalCaseResults, {
		fields: [judgeLabels.evalCaseResultId],
		references: [evalCaseResults.id]
	}),
	user: one(users, {
		fields: [judgeLabels.labeledBy],
		references: [users.id]
	}),
}));

export const auditLogRelations = relations(auditLog, ({one}) => ({
	workspace: one(workspaces, {
		fields: [auditLog.workspaceId],
		references: [workspaces.id]
	}),
	user: one(users, {
		fields: [auditLog.actorUserId],
		references: [users.id]
	}),
}));

export const workspaceMembersRelations = relations(workspaceMembers, ({one}) => ({
	workspace: one(workspaces, {
		fields: [workspaceMembers.workspaceId],
		references: [workspaces.id]
	}),
	user: one(users, {
		fields: [workspaceMembers.userId],
		references: [users.id]
	}),
}));

export const embeddingCacheRelations = relations(embeddingCache, ({one}) => ({
	workspace: one(workspaces, {
		fields: [embeddingCache.workspaceId],
		references: [workspaces.id]
	}),
}));

export const messageFeedbackRelations = relations(messageFeedback, ({one}) => ({
	message: one(messages, {
		fields: [messageFeedback.messageId],
		references: [messages.id]
	}),
	workspace: one(workspaces, {
		fields: [messageFeedback.workspaceId],
		references: [workspaces.id]
	}),
	user: one(users, {
		fields: [messageFeedback.userId],
		references: [users.id]
	}),
}));

export const documentIndexStatusRelations = relations(documentIndexStatus, ({one}) => ({
	document: one(documents, {
		fields: [documentIndexStatus.documentId],
		references: [documents.id]
	}),
	indexConfig: one(indexConfigs, {
		fields: [documentIndexStatus.indexConfigId],
		references: [indexConfigs.id]
	}),
	workspace: one(workspaces, {
		fields: [documentIndexStatus.workspaceId],
		references: [workspaces.id]
	}),
}));

export const idempotencyKeysRelations = relations(idempotencyKeys, ({one}) => ({
	workspace: one(workspaces, {
		fields: [idempotencyKeys.workspaceId],
		references: [workspaces.id]
	}),
}));

export const messageCitationsRelations = relations(messageCitations, ({one}) => ({
	message: one(messages, {
		fields: [messageCitations.messageId],
		references: [messages.id]
	}),
	workspace: one(workspaces, {
		fields: [messageCitations.workspaceId],
		references: [workspaces.id]
	}),
	chunk: one(chunks, {
		fields: [messageCitations.chunkId],
		references: [chunks.id]
	}),
	document: one(documents, {
		fields: [messageCitations.documentId],
		references: [documents.id]
	}),
}));