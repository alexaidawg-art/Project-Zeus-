"""Opt-in, bounded educational live-show planning with reviewed fact cards."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


@dataclass(frozen=True)
class Topic:
    """An editorially reviewed lesson outline, not viewer-supplied instructions."""

    title: str
    points: tuple[str, ...]
    sources: tuple[str, ...]


TOPICS = (
    Topic(
        "What would it take to live on Mars?",
        (
            ("Imagine packing not just clothes but a miniature Earth. A Mars crew must "
            "bring or produce reliable air, water, food, power and shelter."),
            ("Space radiation and isolation are major risks. Crews need protection, "
            "medical planning and ways to work safely when Earth is far away."),
            ("Mars missions cannot rely on regular deliveries from Earth. Recycling "
            "water and air and preparing backup systems makes a habitat more resilient."),
            ("NASA's MOXIE experiment demonstrated making oxygen from the Martian "
            "atmosphere. A much larger system would be needed for a crew."),
            ("Robotic exploration can help us understand local conditions before "
            "human explorers arrive. A settlement is still a goal, not a guarantee."),
            ("Which challenge would you solve first: energy, shelter, life support "
            "or communication? Every choice changes the other engineering decisions."),
        ),
        (
            "https://www.nasa.gov/humans-in-space/humans-to-mars/",
            "https://www.nasa.gov/hrp/hazards/",
            ("https://www.nasa.gov/space-technology-mission-directorate/tdm/"
            "mars-oxygen-in-situ-resource-utilization-experiment-moxie/"),
        ),
    ),
    Topic(
        "Into the deep ocean",
        (
            ("The deep sea is dark, cold and under enormous pressure. Ocean "
            "exploration asks engineers to design instruments for a very different world."),
            ("Remotely operated vehicles let people explore from a ship. Autonomous "
            "underwater vehicles can survey without direct steering at every moment."),
            ("Radio communication does not work underwater the way it does in air. "
            "Some robots use sound-based communication and navigation."),
            ("Hydrothermal vent ecosystems can rely on chemical energy rather "
            "than energy from sunlight. Life can thrive in surprising conditions."),
            ("Scientists collect images and samples to learn about the chemistry, "
            "geology and biology of the seafloor."),
            ("If you could send one scientific instrument into the deep sea, "
            "what would you measure and why?"),
        ),
        (
            "https://oceanexplorer.noaa.gov/explainers/technology/",
            "https://oceanexplorer.noaa.gov/ocean-fact/deep-habitat/",
        ),
    ),
    Topic(
        "Powering the cities of tomorrow",
        (
            ("An electrical grid balances supply and demand. Sunlight and wind "
            "vary, while homes and businesses need electricity at different times."),
            ("Energy storage can shift electricity from times of abundance to "
            "times of higher demand. Batteries are one way to do this."),
            ("Pumped hydropower stores energy by moving water uphill and later "
            "letting it flow downhill through turbines."),
            ("A microgrid can coordinate local power sources and loads. Some can "
            "operate independently during a wider power outage."),
            ("Designing a resilient city involves trade-offs between cost, reliable "
            "power, energy efficiency and the ability to recover from disruptions."),
            ("Imagine your town could fund one energy project. Would you pick "
            "storage, efficiency or more generation? What evidence would you need?"),
        ),
        (
            "https://www.energy.gov/cmei/systems/energy-storage-basics",
            ("https://www.energy.gov/cmei/systems/"
            "solar-integration-distributed-energy-resources-and-microgrids-basics"),
        ),
    ),
    Topic(
        "Finding worlds beyond our Solar System",
        (
            ("Astronomers often find exoplanets indirectly. A planet crossing "
            "in front of a star can make the star appear slightly dimmer."),
            ("Repeated transits can help reveal orbital period, while the "
            "depth of the dip provides clues about the planet's relative size."),
            ("A star's motion can also reveal an orbiting planet through "
            "its gravitational pull. Different methods provide different information."),
            ("The habitable zone is where surface liquid water could be possible "
            "under suitable conditions. It does not guarantee a planet has life."),
            ("Studying starlight filtered through an atmosphere can reveal clues "
            "about its composition. A possible biosignature is not proof by itself."),
            ("What would convince you that a faraway world might harbor life? "
            "Think about independent evidence rather than a single exciting claim."),
        ),
        (
            "https://science.nasa.gov/exoplanets/whats-a-transit/",
            "https://science.nasa.gov/exoplanets/big-questions/",
            "https://science.nasa.gov/exoplanets/habitable-zone/",
        ),
    ),
    Topic(
        "Designing a game from one simple idea",
        (
            ("A game prototype can begin with one repeated action and one clear goal. "
            "Imagine a tiny dungeon where the player must decide when to attack."),
            ("A feedback loop connects the player's decision to a visible consequence. "
            "The next decision becomes interesting because of what just happened."),
            ("An enemy can telegraph its next action so the player has information "
            "before making a decision. Fairness need not mean an easy game."),
            ("A test player may struggle where the designer expects confidence. "
            "Observation is more useful than assuming every rule is obvious."),
            ("A small playable prototype helps the designer test one idea before "
            "investing in a giant world, expensive art or complicated systems."),
            ("Imagine designing one unexpected enemy for a dungeon. What choice "
            "would it force the player to make?"),
        ),
        (),
    ),
)


@dataclass
class LiveProgram:
    """Rotate editorial topics by local date; track bounded segment progress."""

    timezone_name: str = "UTC"
    topic: Topic | None = None
    point_index: int = 0
    session_number: int = 0
    comment_due: bool = False
    topic_override: str | None = None

    def __post_init__(self) -> None:
        try:
            ZoneInfo(self.timezone_name)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError("ZEUS_SHOW_TIMEZONE must be an IANA timezone") from exc
        if self.topic_override not in (None, "mars"):
            raise ValueError("ZEUS_SHOW_TOPIC must be mars or omitted")

    def start(self, timestamp: float) -> None:
        day = datetime.fromtimestamp(timestamp, ZoneInfo(self.timezone_name)).date()
        index = (day - date(2026, 12, 21)).days % len(TOPICS)
        self.topic = TOPICS[0 if self.topic_override == "mars" else index]
        self.point_index = 0
        self.session_number += 1
        self.comment_due = False

    def has_point(self) -> bool:
        return self.topic is not None and self.point_index < len(self.topic.points)

    def next_point(self) -> tuple[Topic, int, str] | None:
        topic = self.topic
        if topic is None or not self.has_point():
            return None
        index = self.point_index
        self.point_index += 1
        self.comment_due = True
        return topic, index, topic.points[index]
