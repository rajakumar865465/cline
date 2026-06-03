/**
 * Bedrock Models Provider
 * 
 * Provides a unified interface for accessing Bedrock models from both static and dynamic sources.
 * Merges static fallback models with dynamically discovered models from AWS APIs.
 */

import { type BedrockModelId, bedrockModels, type ModelInfo } from "@shared/api"
import { Logger } from "@/shared/services/Logger"
import { BedrockModelDiscovery, type BedrockAuthConfig } from "./bedrock-model-discovery"

export interface BedrockModelEntry {
	id: string
	info: ModelInfo
	source: "static" | "dynamic"
	displayName?: string
}

/**
 * Provides access to Bedrock models with dynamic discovery support
 */
export class BedrockModelsProvider {
	private static dynamicModelsCache: Map<string, BedrockModelEntry> | null = null
	private static lastAuthConfig: string | null = null

	/**
	 * Gets all available Bedrock models (static + dynamic)
	 */
	static async getAllModels(authConfig?: BedrockAuthConfig): Promise<Record<string, ModelInfo>> {
		const allModels: Record<string, ModelInfo> = {}

		// Start with static models
		for (const [id, info] of Object.entries(bedrockModels)) {
			allModels[id] = info
		}

		// Add dynamic models if auth config is provided
		if (authConfig) {
			try {
				const dynamicModels = await this.getDynamicModels(authConfig)
				for (const [id, entry] of dynamicModels.entries()) {
					// Don't override static models with dynamic ones (static are more reliable)
					if (!allModels[id]) {
						allModels[id] = entry.info
					}
				}
			} catch (error) {
				Logger.warn("Failed to fetch dynamic Bedrock models, using static list only:", error)
			}
		}

		return allModels
	}

	/**
	 * Gets dynamic models with caching
	 */
	static async getDynamicModels(authConfig: BedrockAuthConfig): Promise<Map<string, BedrockModelEntry>> {
		// Check if auth config changed
		const authConfigKey = JSON.stringify(authConfig)
		if (this.lastAuthConfig !== authConfigKey) {
			this.dynamicModelsCache = null
			this.lastAuthConfig = authConfigKey
			BedrockModelDiscovery.clearCache()
		}

		// Return cached if available
		if (this.dynamicModelsCache) {
			return this.dynamicModelsCache
		}

		// Discover models
		const discovered = await BedrockModelDiscovery.discoverModels(authConfig)
		const modelsMap = new Map<string, BedrockModelEntry>()

		for (const model of discovered) {
			modelsMap.set(model.modelId, {
				id: model.modelId,
				info: model.info,
				source: "dynamic",
				displayName: model.modelName || model.modelId,
			})
		}

		this.dynamicModelsCache = modelsMap
		return modelsMap
	}

	/**
	 * Gets model info for a specific model ID (checks both static and dynamic)
	 */
	static async getModelInfo(modelId: string, authConfig?: BedrockAuthConfig): Promise<ModelInfo | undefined> {
		// Check static models first
		if (modelId in bedrockModels) {
			return bedrockModels[modelId as BedrockModelId]
		}

		// Check dynamic models if auth config provided
		if (authConfig) {
			try {
				const dynamicModels = await this.getDynamicModels(authConfig)
				const entry = dynamicModels.get(modelId)
				if (entry) {
					return entry.info
				}
			} catch (error) {
				Logger.warn(`Failed to get dynamic model info for ${modelId}:`, error)
			}
		}

		// For custom models (inference profiles, ARNs), return a safe default
		if (this.isCustomModelId(modelId)) {
			return this.getDefaultModelInfoForCustom(modelId)
		}

		return undefined
	}

	/**
	 * Checks if a model ID is a custom/inference profile/ARN
	 */
	static isCustomModelId(modelId: string): boolean {
		return (
			modelId.startsWith("arn:") ||
			modelId.startsWith("us.") ||
			modelId.startsWith("eu.") ||
			modelId.startsWith("ap.") ||
			modelId.startsWith("jp.") ||
			modelId.startsWith("apac.") ||
			modelId.startsWith("global.")
		)
	}

	/**
	 * Gets default model info for custom model IDs
	 */
	static getDefaultModelInfoForCustom(modelId: string): ModelInfo {
		const id = modelId.toLowerCase()

		// Try to infer capabilities from model ID
		const isClaudeOpus4 = id.includes("opus-4")
		const isClaudeSonnet4 = id.includes("sonnet-4")
		const isClaudeHaiku4 = id.includes("haiku-4")
		const isClaude = id.includes("claude") || id.includes("anthropic")
		const isNova = id.includes("nova")
		const isMiniMax = id.includes("minimax")

		// Opus 4.x models
		if (isClaudeOpus4) {
			return {
				maxTokens: 128_000,
				contextWindow: id.includes(":1m") ? 1_000_000 : 200_000,
				supportsImages: true,
				supportsPromptCache: true,
				supportsReasoning: true,
				supportsGlobalEndpoint: id.startsWith("global."),
			}
		}

		// Sonnet/Haiku 4.x models
		if (isClaudeSonnet4 || isClaudeHaiku4) {
			return {
				maxTokens: 64_000,
				contextWindow: id.includes(":1m") || id.includes("sonnet-4-6") ? 1_000_000 : 200_000,
				supportsImages: true,
				supportsPromptCache: true,
				supportsReasoning: true,
				supportsGlobalEndpoint: id.startsWith("global."),
			}
		}

		// Other Claude models
		if (isClaude) {
			return {
				maxTokens: 8_192,
				contextWindow: 200_000,
				supportsImages: true,
				supportsPromptCache: false,
			}
		}

		// Nova models
		if (isNova) {
			return {
				maxTokens: 5_000,
				contextWindow: 300_000,
				supportsImages: true,
				supportsPromptCache: true,
			}
		}

		// MiniMax
		if (isMiniMax) {
			return {
				maxTokens: 16_000,
				contextWindow: 128_000,
				supportsImages: false,
				supportsPromptCache: false,
			}
		}

		// Conservative default for unknown models
		return {
			maxTokens: 8_192,
			contextWindow: 128_000,
			supportsImages: false,
			supportsPromptCache: false,
		}
	}

	/**
	 * Clears all caches
	 */
	static clearCache(): void {
		this.dynamicModelsCache = null
		this.lastAuthConfig = null
		BedrockModelDiscovery.clearCache()
	}
}
