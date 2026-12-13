import re
from threading import Thread

import pytest
from playwright.sync_api import expect
from werkzeug.serving import make_server


@pytest.fixture
def dashboard_url(flask_app, mock_ai):
    server = make_server("127.0.0.1", 0, flask_app)
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/"
    finally:
        server.shutdown()
        worker.join()
        server.server_close()


def open_dashboard(page, url):
    with page.expect_response(lambda response: response.url == url + "api/appointments"):
        response = page.goto(url)
    assert response is not None
    assert response.status == 200


def book_appointment(page, url):
    with page.expect_response(
        lambda response: response.url == url + "api/predict"
        and response.request.method == "POST"
    ) as booking:
        page.get_by_role("button", name="Book and Assess Appointment").click()
    assert booking.value.status == 200
    expect(page.locator("#message")).to_have_text("Appointment saved successfully.")
    return booking.value.json()


def test_ST_01_dashboard_is_reachable_and_controls_are_accessible(page, dashboard_url):
    open_dashboard(page, dashboard_url)
    expect(page).to_have_title("AttendWise Dashboard")
    expect(page.locator("html")).to_have_attribute("lang", "en")
    expect(page.get_by_role("heading", name="Appointment Dashboard")).to_be_visible()
    expect(page.get_by_role("heading", name="Appointment History")).to_be_visible()
    expect(page.get_by_role("heading", name="Inference Logs")).to_be_visible()
    expect(page.get_by_label("Patient Age")).to_be_editable()
    expect(page.get_by_label("Enable AI Prediction")).to_be_checked()
    expect(page.locator("#reviewButton")).to_be_disabled()
    expect(page.locator("#message")).to_have_attribute("role", "status")
    page.keyboard.press("Tab")
    expect(page.get_by_label("Patient Age")).to_be_focused()


def test_ST_02_complete_booking_updates_dashboard_and_logs(page, dashboard_url, mock_ai):
    open_dashboard(page, dashboard_url)
    page.get_by_label("Patient Age").fill("42")
    page.get_by_label("Appointment Weekday").select_option("4")
    booking = book_appointment(page, dashboard_url)
    expect(page.locator("#total")).to_have_text("1")
    expect(page.locator("#appointmentTable tr")).to_have_count(1)
    expect(page.locator("#appointmentTable tr").get_by_role("cell").first).to_have_text(
        str(booking["appointment_id"])
    )
    expect(page.locator("#logTable tr")).to_have_count(1)
    expect(page.locator("#logTable tr").get_by_role("cell").nth(1)).to_have_text("AI")
    mock_ai.assert_called_once()
    submitted = mock_ai.call_args.args[0]
    assert submitted["Age"] == 42
    assert submitted["Weekday"] == 4


def test_ST_03_invalid_input_is_blocked_and_server_errors_are_displayed(
    page, dashboard_url, db_rows, mock_ai
):
    open_dashboard(page, dashboard_url)
    age = page.get_by_label("Patient Age")
    age.fill("121")
    page.get_by_role("button", name="Book and Assess Appointment").click()
    assert age.evaluate("(input) => input.validity.rangeOverflow")
    expect(page.locator("#risk")).to_have_text("Awaiting Prediction")

    age.fill("28")
    page.get_by_label("Previous No-Shows").fill("6")
    with page.expect_response(lambda response: response.url == dashboard_url + "api/predict") as rejected:
        page.get_by_role("button", name="Book and Assess Appointment").click()
    assert rejected.value.status == 400
    expect(page.locator("#message")).to_have_text("No-shows cannot exceed appointments")
    expect(page.locator("#appointmentTable tr")).to_have_count(0)
    assert db_rows("SELECT appointment_id FROM appointments") == []
    mock_ai.assert_not_called()


def test_ST_04_displays_risk_assessment_details(page, dashboard_url, ai_result):
    ai_result["probability"] = 0.25
    open_dashboard(page, dashboard_url)
    book_appointment(page, dashboard_url)
    expect(page.locator("#risk")).to_have_text("MEDIUM")
    expect(page.locator("#risk")).to_have_class("risk MEDIUM")
    expect(page.locator("#probability")).to_have_text("25.00%")
    expect(page.locator("#source")).to_have_text("AI")
    expect(page.locator("#confidence")).to_have_text("MEDIUM")
    expect(page.locator("#version")).to_have_text("1.0")
    expect(page.locator("#latency")).to_have_text("12.5 ms")
    expect(page.locator("#recommendation")).to_have_text("Suggest additional reminder")
    expect(page.locator("#fallback")).to_have_text("None")


def test_ST_05_staff_can_correct_a_flagged_assessment(page, dashboard_url):
    open_dashboard(page, dashboard_url)
    page.get_by_label("Enable AI Prediction").uncheck()
    book_appointment(page, dashboard_url)
    expect(page.locator("#review")).to_have_text("Required")
    expect(page.locator("#reviewCount")).to_have_text("1")
    expect(page.get_by_label("Corrected Risk (if correcting)")).to_be_disabled()
    page.get_by_label("Review Decision").select_option("CORRECT")
    page.get_by_label("Corrected Risk (if correcting)").select_option("LOW")
    page.get_by_role("button", name="Save Review Decision").click()
    expect(page.locator("#reviewMessage")).to_have_text("Review saved successfully")
    expect(page.locator("#reviewCount")).to_have_text("0")
    row = page.locator("#appointmentTable tr")
    expect(row).to_contain_text(re.compile("CORRECT . LOW"))
    expect(row.get_by_role("cell").nth(1)).to_have_text("HIGH")
    expect(page.locator("#reviewButton")).to_be_disabled()


def test_ST_06_history_survives_new_browser_session(page, browser, dashboard_url):
    open_dashboard(page, dashboard_url)
    first = book_appointment(page, dashboard_url)
    second = book_appointment(page, dashboard_url)

    new_page = browser.new_page()
    try:
        open_dashboard(new_page, dashboard_url)
        expect(new_page.locator("#total")).to_have_text("2")
        rows = new_page.locator("#appointmentTable tr")
        expect(rows).to_have_count(2)
        for index, booking in enumerate([second, first]):
            cells = rows.nth(index).get_by_role("cell")
            expect(cells.nth(0)).to_have_text(str(booking["appointment_id"]))
            expect(cells.nth(5)).to_have_text("BOOKED")
    finally:
        new_page.context.close()


def test_ST_07_high_ai_risk_stays_booked(page, dashboard_url, db_rows):
    open_dashboard(page, dashboard_url)
    result = book_appointment(page, dashboard_url)
    assert result["source"] == "AI"
    assert result["appointment_status"] == "BOOKED"
    expect(page.locator("#risk")).to_have_text("HIGH")
    expect(page.locator("#highRisk")).to_have_text("1")
    expect(page.locator("#recommendation")).to_have_text("Suggest phone confirmation")
    expect(page.locator("#status")).to_have_text("BOOKED")
    expect(page.locator("#appointmentTable tr").get_by_role("cell").last).to_have_text("BOOKED")
    assert db_rows(
        "SELECT status FROM appointments WHERE appointment_id = ?", (result["appointment_id"],)
    ) == [{"status": "BOOKED"}]
