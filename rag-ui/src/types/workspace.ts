export type Subject = {
  id: string
  name: string
  slug: string
  description: string | null
  vectorCollectionName: string
  createdAt: string
  chunkCount?: number
  documentCount?: number
  hasIndexedDocuments?: boolean
  indexedDocumentTitles?: string[]
  indexedHeadings?: string[]
}

export type User = {
  id: string
  email: string
  createdAt: string
}

export type ChatSession = {
  id: string
  userId: string
  subjectId: string
  title: string
  createdAt: string
  updatedAt: string
}

export type Source = {
  id?: string
  title?: string
  page?: number
  score?: number
  excerpt?: string
  snippet?: string
  heading?: string
}

export type Message = {
  id: string
  sessionId: string
  sender: 'user' | 'assistant'
  content: string
  sources: Source[]
  ragMetadata: Record<string, unknown>
  createdAt: string
  isStreaming?: boolean
}

export type StudySummary = {
  summary: string
  sources: Source[]
}

export type StudyQuestion = {
  question: string
  options: Record<'A' | 'B' | 'C' | 'D', string>
  answer: 'A' | 'B' | 'C' | 'D'
  explanation: string
  source: StudyCitation
}

export type StudyFlashcard = {
  term: string
  definition: string
  source: StudyCitation
}

export type StudyCitation = {
  id: string
  title: string
  page: number
}

export type StudyQuiz =
  | { mode: 'mcq'; topic: string | null; questions: StudyQuestion[] }
  | { mode: 'flashcards'; topic: string | null; flashcards: StudyFlashcard[] }
