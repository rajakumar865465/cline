
/**
 * AWS Bedrock Dynamic Model Discovery Service
 * 
 * This service provides dynamic model listing from AWS Bedrock APIs.
 * It attempts to fetch available models using ListFoundationModels and ListInferenceProfiles.
 * Falls back gracefully to static model list if permissions are unavailable.
 */

import { BedrockClient, ListFoundationModelsCommand, ListInferenceProfilesCommand } from "@aws-sdk/client-bedrock"
import { fromNodeProviderChain } from "@aws-sdk/credential-providers"
import { type ModelInfo } from "@shared/api"
import { Logger } from "@/shared/services/Logger"
import { ExtensionRegistryInfo } from "@/registry"

export interface BedrockAuthConfig {
	awsAccessKey?: string
	awsSecretKey?: string
	awsSessionToken?: string
	awsRegion?: string
	awsAuthentication?: string
	awsBedrockApiKey?: string
	awsUseProfile?: boolean
	awsProfile?: string
}

export interface DynamicBedrockModel {
	modelId: string
	modelName?: string
	providerName?: string
	info: ModelInfo
}

/**
 * Discovers available Bedrock models dynamically from AWS APIs
 */
export class BedrockModelDiscovery {
	private static discoveryCache: {
		models: DynamicBedrockModel[]
		timestamp: number
	} | null = null
	private static readonly CACHE_TTL = 5 * 60 * 1000 // 5 minutes

	/**
	 * Discovers models from AWS Bedrock with caching
	 */
	static async discoverModels(authConfig: BedrockAuthConfig): Promise<DynamicBedrockModel[]> {
		// Check cache first
		if (this.discoveryCache && Date.now() - this.discoveryCache.timestamp < this.CACHE_TTL) {
			return this.discoveryCache.models
		}

		try {
			const client = await this.createBedrockClient(authConfig)
			const models: DynamicBedrockModel[] = []

			// Try to list foundation models
			try {
				const foundationModels = await this.listFoundationModels(client)
				models.push(...foundationModels)
			} catch (error) {
				Logger.warn("Failed to list foundation models (may lack bedrock:ListFoundationModels permission):", error)
			}

			// Try to list inference profiles
			try {
				const inferenceProfiles = await this.listInferenceProfiles(client)
				models.push(...inferenceProfiles)
			} catch (error) {
				Logger.warn("Failed to list inference profiles (may lack bedrock:ListInferenceProfiles permission):", error)
			}

			// Cache the results
			this.discoveryCache = {
				models,
				timestamp: Date.now(),
			}

			if (models.length > 0) {
				Logger.log(`Discovered ${models.length} Bedrock models dynamically`)
			}

			return models
		} catch (error) {
			Logger.warn("Bedrock model discovery failed, falling back to static list:", error)
			return []
		}
	}

	/**
	 * Clears the discovery cache (useful for testing or when credentials change)
	 */
	static clearCache(): void {
		this.discoveryCache = null
	}

	/**
	 * Creates a Bedrock client for control plane operations
	 */
	private static async createBedrockClient(authConfig: BedrockAuthConfig): Promise<BedrockClient> {
		let auth: any

		if (authConfig.awsAuthentication === "apikey") {
			auth = {
				token: { token: authConfig.awsBedrockApiKey },
				authSchemePreference: ["httpBearerAuth"],
			}
		} else {
			const credentials = await this.getAwsCredentials(authConfig)
			auth = {
				credentials: {
					accessKeyId: credentials.accessKeyId,
					secretAccessKey: credentials.secretAccessKey,
					sessionToken: credentials.sessionToken,
				},
			}
		}

		return new BedrockClient({
			userAgentAppId: `cline#${ExtensionRegistryInfo.version}`,
			region: authConfig.awsRegion || "us-east-1",
			...auth,
		})
	}

	/**
	 * Gets AWS credentials using the provider chain
	 */
	private static async getAwsCredentials(authConfig: BedrockAuthConfig): Promise<{
		accessKeyId: string
		secretAccessKey: string
		sessionToken?: string
	}> {
		const providerOptions: any = {
			clientConfig: {
				userAgentAppId: `cline#${ExtensionRegistryInfo.version}`,
			},
		}

		const useProfile =
			(authConfig.awsAuthentication === undefined && authConfig.awsUseProfile) ||
			authConfig.awsAuthentication === "profile"

		if (useProfile) {
			providerOptions.ignoreCache = true
			if (authConfig.awsProfile) {
				providerOptions.profile = authConfig.awsProfile
			}
		}

		const providerChain = fromNodeProviderChain(providerOptions)

		// Temporarily set environment variables
		const previousEnv = Object.assign({}, process.env)
		try {
			if (authConfig.awsRegion) {
				process.env.AWS_REGION = authConfig.awsRegion
			}
			if (useProfile) {
				if (authConfig.awsProfile) {
					process.env.AWS_PROFILE = authConfig.awsProfile
				}
			} else {
				delete process.env.AWS_PROFILE
				if (authConfig.awsAccessKey) {
					process.env.AWS_ACCESS_KEY_ID = authConfig.awsAccessKey
				}
				if (authConfig.awsSecretKey) {
					process.env.AWS_SECRET_ACCESS_KEY = authConfig.awsSecretKey
				}
				if (authConfig.awsSessionToken) {
					process.env.AWS_SESSION_TOKEN = authConfig.awsSessionToken
				}
			}

			return await providerChain()
		} finally {
			// Restore environment
			for (const key in process.env) {
				if (!(key in previousEnv)) {
					delete process.env[key]
				}
			}
			for (const key in previousEnv) {
				process.env[key] = previousEnv[key]
			}
		}
	}

	/**
	 * Lists foundation models from Bedrock
	 */
	private static async listFoundationModels(client: BedrockClient): Promise<DynamicBedrockModel[]> {
		const command = new ListFoundationModelsCommand({})
		const response = await (client as any).send(command)

		const models: DynamicBedrockModel[] = []

		if (response.modelSummaries) {
			for (const summary of response.modelSummaries) {
				if (!summary.modelId) continue

				if (!this.isChatModel(summary.modelId, summary.inputModalities, summary.outputModalities)) {
					continue
				}
				
				// Extract model info from summary
				const info: ModelInfo = {
					name: summary.modelId,
					maxTokens: this.estimateMaxTokens(summary.modelId, summary.outputModalities),
					contextWindow: this.estimateContextWindow(summary.modelId),
					supportsImages: summary.inputModalities?.includes("IMAGE") || false,
					supportsPromptCache: this.supportsPromptCache(summary.modelId),
					supportsReasoning: this.supportsReasoning(summary.modelId),
					// Don't set pricing - let it be undefined for unknown models
				}

				models.push({
					modelId: summary.modelId,
					modelName: summary.modelName,
					providerName: summary.providerName,
					info,
				})
			}
		}

		return models
	}

	/**
	 * Lists inference profiles from Bedrock
	 */
	private static async listInferenceProfiles(client: BedrockClient): Promise<DynamicBedrockModel[]> {
		try {
			const command = new ListInferenceProfilesCommand({})
			const response = await (client as any).send(command)

			const models: DynamicBedrockModel[] = []

			if (response.inferenceProfileSummaries) {
				for (const profile of response.inferenceProfileSummaries) {
					if (!profile.inferenceProfileId) continue

					// Extract base model info if available
					const baseModelId = profile.models?.[0]?.modelArn?.split("/").pop()

					const info: ModelInfo = {
						name: profile.inferenceProfileId,
						maxTokens: this.estimateMaxTokens(profile.inferenceProfileId, undefined),
						contextWindow: this.estimateContextWindow(profile.inferenceProfileId),
						supportsImages: this.supportsImages(profile.inferenceProfileId),
						supportsPromptCache: this.supportsPromptCache(profile.inferenceProfileId),
						supportsReasoning: this.supportsReasoning(profile.inferenceProfileId),
						supportsGlobalEndpoint: profile.inferenceProfileId?.startsWith("global.") || false,
					}

					models.push({
						modelId: profile.inferenceProfileId,
						modelName: profile.inferenceProfileName,
						providerName: baseModelId ? this.extractProviderName(baseModelId) : undefined,
						info,
					})
				}
			}

			return models
		} catch (error: any) {
			// ListInferenceProfiles may not be available in all SDK versions
			if (error.name === "UnknownOperationException" || error.message?.includes("not found")) {
				Logger.warn("ListInferenceProfiles not available in this SDK version")
				return []
			}
			throw error
		}
	}

	/**
	 * Estimates max output tokens based on model ID
	 */
	private static estimateMaxTokens(modelId: string, outputModalities?: string[]): number {
		const id = modelId.toLowerCase()

		// Claude Opus models with higher limits
		if (id.includes("opus-4-8") || id.includes("opus-4-7") || id.includes("opus-4-6")) {
			return 128_000
		}

		// Claude Sonnet/Haiku 4.x models
		if (id.includes("claude") && (id.includes("sonnet-4") || id.includes("haiku-4"))) {
			return 64_000
		}

		// Claude 3.7 Sonnet
		if (id.includes("claude-3-7")) {
			return 128_000
		}

		// Amazon Nova models
		if (id.includes("nova-premier")) {
			return 10_000
		}
		if (id.includes("nova")) {
			return 5_000
		}

		// MiniMax
		if (id.includes("minimax")) {
			return 16_000
		}

		// Default conservative estimate
		return 8_192
	}

	private static isChatModel(modelId: string, _inputModalities?: string[], outputModalities?: string[]): boolean {
		const id = modelId.toLowerCase()

		if (outputModalities?.length && !outputModalities.includes("TEXT")) {
			return false
		}

		return !/(?:embed|embedding|rerank|safeguard|sonic|reel|marengo|pegasus|stable-|upscale|remove-background|erase-object|outpaint|inpaint|style-transfer|search-re|control-|canvas)/.test(
			id,
		)
	}

	/**
	 * Estimates context window based on model ID
	 */
	private static estimateContextWindow(modelId: string): number {
		const id = modelId.toLowerCase()

		// 1M context models
		if (id.includes(":1m") || id.includes("sonnet-4-6") || id.includes("opus-4")) {
			return 1_000_000
		}

		// Nova Premier and Nova 2
		if (id.includes("nova-premier") || id.includes("nova-2")) {
			return 1_000_000
		}

		// Nova Pro/Lite
		if (id.includes("nova-pro") || id.includes("nova-lite")) {
			return 300_000
		}

		// Qwen models
		if (id.includes("qwen")) {
			return 262_144
		}

		// Claude models (default 200K)
		if (id.includes("claude")) {
			return 200_000
		}

		// Default
		return 128_000
	}

	/**
	 * Checks if model supports images
	 */
	private static supportsImages(modelId: string): boolean {
		const id = modelId.toLowerCase()
		return (
			id.includes("claude") ||
			id.includes("nova-premier") ||
			id.includes("nova-pro") ||
			id.includes("nova-lite") ||
			id.includes("nova-2")
		)
	}

	/**
	 * Checks if model supports prompt caching
	 */
	private static supportsPromptCache(modelId: string): boolean {
		const id = modelId.toLowerCase()
		return (
			(id.includes("claude") && !id.includes("claude-3-opus-20240229") && !id.includes("claude-3-sonnet-20240229") && !id.includes("claude-3-haiku-20240307")) ||
			id.includes("nova")
		)
	}

	/**
	 * Checks if model supports reasoning/thinking
	 */
	private static supportsReasoning(modelId: string): boolean {
		const id = modelId.toLowerCase()
		return (
			id.includes("claude") &&
			(id.includes("sonnet-4") || id.includes("opus-4") || id.includes("haiku-4") || id.includes("claude-3-7"))
		)
	}

	/**
	 * Extracts provider name from model ID
	 */
	private static extractProviderName(modelId: string): string {
		if (modelId.includes("anthropic")) return "Anthropic"
		if (modelId.includes("amazon")) return "Amazon"
		if (modelId.includes("mistral")) return "Mistral"
		if (modelId.includes("cohere")) return "Cohere"
		if (modelId.includes("ai21")) return "AI21"
		if (modelId.includes("minimax")) return "MiniMax"
		if (modelId.includes("deepseek")) return "DeepSeek"
		if (modelId.includes("openai")) return "OpenAI"
		if (modelId.includes("qwen")) return "Qwen"
		return "Unknown"
	}

}
