export type MeetingTag = "HEARING" | "VOTE" | "STATED_MEETING" | "LAND_USE";

export interface Utterance {
  t_sec: number;
  speaker: string;
  text: string;
}

export interface Chapter {
  id: string;
  slug: string;
  type: string;
  title: string;
  summary: string;
  start_sec: number;
  end_sec: number;
  utterances: Utterance[];
}

export interface Meeting {
  slug: string;
  body: string;
  title: string;
  topic?: string;
  date: string;
  time: string;
  duration_sec: number;
  // Recording id on the Council's video player; absent when there is no video.
  viebit_hash?: string;
  summary: string[];
  tags: MeetingTag[];
  chapters: Chapter[];
}

export interface BodySummary {
  slug: string;
  name: string;
  meetings: Meeting[];
}
