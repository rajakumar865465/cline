import { afterEach, describe, it } from "mocha"
import sinon from "sinon"
import "should"
import { anthropicModels } from "@shared/api"
import {
	ANTHROPIC_COMPUTER_USE_BETA_2024,
	ANTHROPIC_COMPUTER_USE_BETA_2025,
	ANTHROPIC_FAST_MODE_BETA,
	AnthropicHandler,
	detectComputerUseBeta,
} from "../anthropic"

describe("AnthropicHandler", () => {
	afterEach(() => {
		sinon.restore()
	})

	const createAsyncIterable = (data: readonly unknown[] = []) => ({
		[Symbol.asyncIterator]: async function* () {
			yield* data
		},
	})

	describe("getModel", () => {
		it("should return the fast mode model when configured", () => {
			const handler = new AnthropicHandler({
				apiKey: "test-api-key",
				apiModelId: "claude-opus-4-6:fast",
			})

			const result = handler.getModel()

			result.id.should.equal("claude-opus-4-6:fast")
			result.info.should.deepEqual(anthropicModels["claude-opus-4-6:fast"])
		})

		it("should return the 1m fast mode model when configured", () => {
			const handler = new AnthropicHandler({
				apiKey: "test-api-key",
				apiModelId: "claude-opus-4-6:1m:fast",
			})

			const result = handler.getModel()

			result.id.should.equal("claude-opus-4-6:1m:fast")
			result.info.should.deepEqual(anthropicModels["claude-opus-4-6:1m:fast"])
		})

		it("should return the 4.7 model when configured", () => {
			const handler = new AnthropicHandler({
				apiKey: "test-api-key",
				apiModelId: "claude-opus-4-7",
			})

			const result = handler.getModel()

			result.id.should.equal("claude-opus-4-7")
			result.info.should.deepEqual(anthropicModels["claude-opus-4-7"])
		})

		it("should return the 4.7 1m model when configured", () => {
			const handler = new AnthropicHandler({
				apiKey: "test-api-key",
				apiModelId: "claude-opus-4-7:1m",
			})

			const result = handler.getModel()

			result.id.should.equal("claude-opus-4-7:1m")
			result.info.should.deepEqual(anthropicModels["claude-opus-4-7:1m"])
		})
	})

	describe("createMessage", () => {
		it("should route fast mode requests through the beta messages API", async () => {
			const handler = new AnthropicHandler({
				apiKey: "test-api-key",
				apiModelId: "claude-opus-4-6:fast",
			})

			const standardCreate = sinon.stub().resolves(createAsyncIterable())
			const betaCreate = sinon.stub().callsFake(function (this: { _client?: object }, _params: unknown) {
				should.exist(this._client)
				return Promise.resolve(createAsyncIterable())
			})

			sinon.stub(handler as unknown as { ensureClient: () => unknown }, "ensureClient").returns({
				messages: {
					create: standardCreate,
				},
				beta: {
					messages: {
						_client: {},
						create: betaCreate,
					},
				},
			})

			for await (const _chunk of handler.createMessage("system prompt", [{ role: "user", content: "Hello" }])) {
			}

			sinon.assert.notCalled(standardCreate)
			sinon.assert.calledOnce(betaCreate)
			sinon.assert.calledWithMatch(betaCreate, {
				model: "claude-opus-4-6",
				betas: [ANTHROPIC_FAST_MODE_BETA],
				speed: "fast",
				stream: true,
			})
		})

		it("should include the 1m beta when routing 1m fast mode requests through the beta messages API", async () => {
			const handler = new AnthropicHandler({
				apiKey: "test-api-key",
				apiModelId: "claude-opus-4-6:1m:fast",
			})

			const standardCreate = sinon.stub().resolves(createAsyncIterable())
			const betaCreate = sinon.stub().callsFake(function (this: { _client?: object }, _params: unknown) {
				should.exist(this._client)
				return Promise.resolve(createAsyncIterable())
			})

			sinon.stub(handler as unknown as { ensureClient: () => unknown }, "ensureClient").returns({
				messages: {
					create: standardCreate,
				},
				beta: {
					messages: {
						_client: {},
						create: betaCreate,
					},
				},
			})

			for await (const _chunk of handler.createMessage("system prompt", [{ role: "user", content: "Hello" }])) {
			}

			sinon.assert.notCalled(standardCreate)
			sinon.assert.calledOnce(betaCreate)
			sinon.assert.calledWithMatch(betaCreate, {
				model: "claude-opus-4-6",
				betas: [ANTHROPIC_FAST_MODE_BETA, "context-1m-2025-08-07"],
				speed: "fast",
				stream: true,
			})
		})

		it("should include the 1m beta header for Claude Opus 4.7 1m requests", async () => {
			const handler = new AnthropicHandler({
				apiKey: "test-api-key",
				apiModelId: "claude-opus-4-7:1m",
				reasoningEffort: "high",
			})

			const standardCreate = sinon.stub().resolves(createAsyncIterable())

			sinon.stub(handler as unknown as { ensureClient: () => unknown }, "ensureClient").returns({
				messages: {
					create: standardCreate,
				},
				beta: {
					messages: {
						_client: {},
						create: sinon.stub().resolves(createAsyncIterable()),
					},
				},
			})

			for await (const _chunk of handler.createMessage("system prompt", [{ role: "user", content: "Hello" }])) {
			}

			sinon.assert.calledOnce(standardCreate)
			const requestBody = standardCreate.firstCall.args[0] as Record<string, any>
			const requestOptions = standardCreate.firstCall.args[1] as Record<string, any>
			requestBody.model.should.equal("claude-opus-4-7")
			requestBody.thinking.should.deepEqual({ type: "adaptive" })
			requestOptions.should.deepEqual({
				headers: {
					"anthropic-beta": "context-1m-2025-08-07",
				},
			})
		})

		it("should use adaptive thinking and output_config for Claude Opus adaptive models", async () => {
			const handler = new AnthropicHandler({
				apiKey: "test-api-key",
				apiModelId: "claude-opus-4-7",
				reasoningEffort: "xhigh",
			})

			const standardCreate = sinon.stub().resolves(createAsyncIterable())

			sinon.stub(handler as unknown as { ensureClient: () => unknown }, "ensureClient").returns({
				messages: {
					create: standardCreate,
				},
				beta: {
					messages: {
						_client: {},
						create: sinon.stub().resolves(createAsyncIterable()),
					},
				},
			})

			for await (const _chunk of handler.createMessage("system prompt", [{ role: "user", content: "Hello" }])) {
			}

			sinon.assert.calledOnce(standardCreate)
			const requestBody = standardCreate.firstCall.args[0] as Record<string, any>
			requestBody.should.have.property("thinking")
			requestBody.thinking.should.deepEqual({ type: "adaptive" })
			requestBody.should.have.property("output_config")
			requestBody.output_config.should.deepEqual({ effort: "xhigh" })
			should(requestBody.temperature).equal(undefined)
		})

		it("should route computer_20250124 tool requests through beta API with computer-use-2025-01-24 beta", async () => {
			const handler = new AnthropicHandler({
				apiKey: "test-api-key",
				apiModelId: "claude-opus-4-7",
			})

			const standardCreate = sinon.stub().resolves(createAsyncIterable())
			const betaCreate = sinon.stub().resolves(createAsyncIterable())

			sinon.stub(handler as unknown as { ensureClient: () => unknown }, "ensureClient").returns({
				messages: { create: standardCreate },
				beta: { messages: { _client: {}, create: betaCreate } },
			})

			const computerTool = {
				type: "computer_20250124",
				name: "computer",
				display_width_px: 1280,
				display_height_px: 800,
			} as any

			for await (const _chunk of handler.createMessage(
				"system",
				[{ role: "user", content: "screenshot" }],
				[computerTool],
			)) {
			}

			sinon.assert.notCalled(standardCreate)
			sinon.assert.calledOnce(betaCreate)
			sinon.assert.calledWithMatch(betaCreate, {
				betas: [ANTHROPIC_COMPUTER_USE_BETA_2025],
				stream: true,
			})
		})

		it("should route computer_20241022 tool requests through beta API with computer-use-2024-10-22 beta", async () => {
			const handler = new AnthropicHandler({
				apiKey: "test-api-key",
				apiModelId: "claude-opus-4-7",
			})

			const standardCreate = sinon.stub().resolves(createAsyncIterable())
			const betaCreate = sinon.stub().resolves(createAsyncIterable())

			sinon.stub(handler as unknown as { ensureClient: () => unknown }, "ensureClient").returns({
				messages: { create: standardCreate },
				beta: { messages: { _client: {}, create: betaCreate } },
			})

			const computerTool = {
				type: "computer_20241022",
				name: "computer",
				display_width_px: 1280,
				display_height_px: 800,
			} as any

			for await (const _chunk of handler.createMessage(
				"system",
				[{ role: "user", content: "screenshot" }],
				[computerTool],
			)) {
			}

			sinon.assert.notCalled(standardCreate)
			sinon.assert.calledOnce(betaCreate)
			sinon.assert.calledWithMatch(betaCreate, {
				betas: [ANTHROPIC_COMPUTER_USE_BETA_2024],
				stream: true,
			})
		})
	})

	describe("detectComputerUseBeta", () => {
		it("should return undefined for no tools", () => {
			should(detectComputerUseBeta(undefined)).equal(undefined)
			should(detectComputerUseBeta([])).equal(undefined)
		})

		it("should return the 2025 beta for computer_20250124 tools", () => {
			const tools = [{ type: "computer_20250124", name: "computer", display_width_px: 1280, display_height_px: 800 }] as any
			should(detectComputerUseBeta(tools)).equal(ANTHROPIC_COMPUTER_USE_BETA_2025)
		})

		it("should return the 2024 beta for computer_20241022 tools", () => {
			const tools = [{ type: "computer_20241022", name: "computer", display_width_px: 1280, display_height_px: 800 }] as any
			should(detectComputerUseBeta(tools)).equal(ANTHROPIC_COMPUTER_USE_BETA_2024)
		})

		it("should return undefined for regular Anthropic tools without computer-use type", () => {
			const tools = [
				{
					name: "bash",
					description: "Run a bash command",
					input_schema: { type: "object", properties: { command: { type: "string" } } },
				},
			] as any
			should(detectComputerUseBeta(tools)).equal(undefined)
		})
	})
})
