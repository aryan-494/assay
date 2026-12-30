/** Dependency-light runner for the same default Vitest protocol cases. */
import { test } from "node:test";
import { registerInternalStreamTests } from "../helpers/internalStreamCases.mjs";

registerInternalStreamTests(test);
