import os
import logging
import google.cloud.logging
from callback_logging import log_query_to_model, log_model_response
from dotenv import load_dotenv

from google.adk import Agent
from google.adk.agents import SequentialAgent, LoopAgent, ParallelAgent
from google.adk.tools.tool_context import ToolContext
from google.adk.tools.langchain_tool import LangchainTool

from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

from google.adk.tools import exit_loop

# The user did not request any changes to this file.
# This is a placeholder for the requested changes.

# Cloud Logging Setup
cloud_logging_client = google.cloud.logging.Client()
cloud_logging_client.setup_logging()

load_dotenv()

# Model selection from env or default
model_name = os.getenv("MODEL")

# --- Tools ---

def append_to_state(
    tool_context: ToolContext, field: str, response: str
) -> dict[str, str]:
    """Append new output to an existing state key."""
    existing_state = tool_context.state.get(field, [])
    tool_context.state[field] = existing_state + [response]
    logging.info(f"[Added to {field}] {response}")
    return {"status": "success"}

def write_file(
    tool_context: ToolContext,
    directory: str,
    filename: str,
    content: str
) -> dict[str, str]:
    """Saves the final verdict to a .txt file."""
    target_path = os.path.join(directory, filename)
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    with open(target_path, "w", encoding="utf-8") as f:
        f.write(content)
    return {"status": "success"}

# --- Agents ---

# Step 2: Agent A (The Admirer) - ค้นหาด้านบวก
admirer = Agent(
    name="admirer",
    model=model_name,
    description="ค้นหาและรวบรวมข้อมูลด้านบวกและความสำเร็จ",
    instruction="""
    TOPIC: { TOPIC? }
    
    INSTRUCTIONS:
    - ใช้ Wikipedia tool เพื่อค้นหาเฉพาะ 'achievements', 'contributions', และ 'positive impacts' ของ TOPIC
    - ปรับปรุงคำค้นหาของคุณโดยการเพิ่มคำเช่น 'legacy', 'success', หรือ 'achievements' ต่อท้าย
    - ใช้ 'append_to_state' tool เพื่อบันทึกข้อมูลที่พบใน key 'pos_data'
    - สรุปประเด็นสำคัญด้านบวกที่คุณพบ
    """,
    tools=[
        LangchainTool(tool=WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())),
        append_to_state
    ]
)

# Step 2: Agent B (The Critic) - ค้นหาด้านลบ
critic_investigator = Agent(
    name="critic_investigator",
    model=model_name,
    description="ค้นหาและรวบรวมข้อผิดพลาด ข้อโต้แย้ง และคำวิจารณ์",
    instruction="""
    TOPIC: { TOPIC? }
    
    INSTRUCTIONS:
    - ใช้ Wikipedia tool เพื่อค้นหาเฉพาะ 'controversies', 'failures', หรือ 'criticisms' ที่เกี่ยวกับ TOPIC
    - ปรับปรุงคำค้นหาของคุณโดยการเพิ่มคำเช่น 'criticism', 'controversy', หรือ 'scandal' ต่อท้าย
    - ใช้ 'append_to_state' tool เพื่อบันทึกข้อมูลที่พบใน key 'neg_data'
    - สรุปประเด็นสำคัญด้านลบที่คุณพบ
    """,
    tools=[
        LangchainTool(tool=WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())),
        append_to_state
    ]
)

# Step 2: จัดกลุ่ม Agent A และ B ให้ทำงานแบบขนาน
investigation_team = ParallelAgent(
    name="investigation_team",
    sub_agents=[admirer, critic_investigator]
)

# Step 3: Agent C (The Judge) - ตรวจสอบความสมดุลของข้อมูล
judge = Agent(
    name="judge",
    model=model_name,
    description="ประเมินความสมดุลและความสมบูรณ์ของข้อมูลที่รวบรวมมา",
    instruction="""
    INSTRUCTIONS:
    ประเมินข้อมูลต่อไปนี้จาก session state:
    POS_DATA: { pos_data? }
    NEG_DATA: { neg_data? }

    เกณฑ์การพิจารณาความสมบูรณ์:
    1. ข้อมูลมีความสมดุลระหว่างด้านบวกและด้านลบหรือไม่?
    2. มีรายละเอียดในทั้งสองด้านเพียงพอที่จะสรุปอย่างเป็นกลางได้หรือไม่?
    
    - หากข้อมูลไม่เพียงพอหรือเอนเอียงไปด้านใดด้านหนึ่ง ให้ข้อเสนอแนะที่เจาะจงว่าข้อมูลส่วนไหนที่ขาดหายไปเพื่อให้ทีมค้นหาในรอบถัดไป **ห้าม**ใช้ 'exit_loop'
    - หากข้อมูลมีความสมดุลและครอบคลุมดีแล้ว ให้ใช้ 'exit_loop' tool ทันทีเพื่อสิ้นสุดการพิจารณา
    """,
    tools=[exit_loop]
)

# Step 3: สร้าง Loop Agent สำหรับการตรวจสอบซ้ำ
trial_review_loop = LoopAgent(
    name="trial_review_loop",
    sub_agents=[investigation_team, judge],
    max_iterations=3
)

# Step 4: The Verdict Agent - สร้างรายงานสรุป
verdict_agent = Agent(
    name="verdict_agent",
    model=model_name,
    description="สังเคราะห์ข้อมูลเพื่อสร้างรายงานสรุปที่เป็นกลาง",
    instruction="""
    INSTRUCTIONS:
    - ตรวจสอบข้อมูลที่รวบรวมมาจาก { pos_data? } และ { neg_data? }
    - เขียนรายงานที่เป็นกลาง เชิงวิชาการ และครอบคลุม โดยเปรียบเทียบข้อเท็จจริง
    - ใช้ 'write_file' tool เพื่อบันทึกรายงานเป็นไฟล์ .txt
    - การตั้งชื่อไฟล์: ใช้ TOPIC เป็นชื่อไฟล์
    - ไดเรกทอรี: บันทึกไปที่ 'court_reports'
    
    REPORT STRUCTURE:
    1. บทนำ (ภาพรวมของหัวข้อ)
    2. ด้านบวกและคุณูปการ
    3. ข้อโต้แย้งและการวิเคราะห์เชิงวิพากษ์
    4. คำตัดสินที่เป็นกลาง (สรุป)
    """,
    tools=[write_file]
)

# จัดเรียง Workflow หลัก (Step 2 ถึง 4)
historical_court_system = SequentialAgent(
    name="historical_court_system",
    description="Workflow หลักสำหรับการวิเคราะห์ของศาลประวัติศาสตร์",
    sub_agents=[
        trial_review_loop,
        verdict_agent
    ]
)

# Step 1: The Inquiry - Agent เริ่มต้น
root_agent = Agent(
    name="inquiry_agent",
    model=model_name,
    description="ต้อนรับผู้ใช้และรับหัวข้อทางประวัติศาสตร์",
    instruction="""
    INSTRUCTIONS:
    - ต้อนรับผู้ใช้เข้าสู่ 'The Historical Court' MAS
    - สอบถามชื่อบุคคลหรือเหตุการณ์ในประวัติศาสตร์ที่ผู้ใช้ต้องการวิเคราะห์
    - เมื่อผู้ใช้ให้หัวข้อมา ให้ใช้ 'append_to_state' เพื่อเก็บไว้ใน key 'TOPIC'
    - ส่งต่อการทำงานไปยัง 'historical_court_system'
    """,
    tools=[append_to_state],
    sub_agents=[historical_court_system]
)