const puppeteer = require('puppeteer');

(async () => {
    const browser = await puppeteer.launch();
    const page = await browser.newPage();
    
    page.on('console', msg => console.log('PAGE LOG:', msg.text()));
    page.on('pageerror', err => console.log('PAGE ERROR:', err.message));
    page.on('response', resp => console.log('RESPONSE:', resp.url(), resp.status()));
    
    await page.goto('http://localhost:8080');
    
    console.log('Clicking first time...');
    await page.click('#submitBtn');
    
    console.log('Waiting for results...');
    await page.waitForFunction(() => document.querySelector('#submitBtn').innerText === 'Predict Crop Yield', {timeout: 5000});
    
    console.log('Clicking second time...');
    await page.click('#submitBtn');
    
    await page.waitForTimeout(1000);
    const text = await page.evaluate(() => document.querySelector('#submitBtn').innerText);
    console.log('Button text after second click:', text);
    
    await browser.close();
})();
